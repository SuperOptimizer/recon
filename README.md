# recon

Tomographic reconstruction of the ESRF BM18 Herculaneum scroll scans (Vesuvius Challenge), from the raw projections, in C23 with
GPU kernels in CUDA C. Built with the microc compiler (`mcc`), which also compiles the `.cu` sources; no nvcc, no cuFFT.

recon reads projection containers made by [ultra](https://github.com/SuperOptimizer/ultra)'s `ultra proj` (lossless or
noise-bounded `pcodec` streams with the BLISS HDF5 masters). ultra is deprecated, so recon carries the ultra sources it needs in
`src/ultra` (`pcodec.c`, `h5.c`, `upc.c`, `threads.c`, `zarr.c`, `json.c`, `http.c` and headers, from ultra a3fe4c9 with a trimmed
`ultra.h`) and `src/third_party/volcomp.h` (zarr.c's volcomp codec, its own licence beside it); no ultra checkout is needed.

## Build

```sh
make                                  # build/recon; MCC defaults to $(HOME)/.local/mcc/mcc
make MCC=/path/to/mcc
build/recon test                      # CPU tests, plus GPU tests when a device is present
```

On Windows, natively (no WSL, no other compiler), with an install of microc's `rootfs/mkwininstall.sh`: `M/mcc.exe make MCC=M/mcc.exe -j16`
makes `out/recon.exe` (out, not build: the file BUILD is in the way); `out/recon.exe test` as above. Tested 2026-12-23 on Windows 11 with an
RTX 5080 Laptop: 32 passed and 2 skipped (they need sample data), on the GPU and with `MCUDA_BACKEND=cpu` (6 min, nearly all of it
`hbp`). No scan has been reconstructed there yet, and of `tools/` only `e2efail_test.sh` was run.

## Main commands

| command | what it does |
|---|---|
| `recon info --scroll DIR` | the acquisition as the BLISS masters describe it (parts, scans, angles, z, timing) |
| `recon calib --scroll DIR --out calib.txt` | part offsets, rotation axis and z scale (detector rows per mm of stage travel), measured from the projections |
| `recon geom --scroll DIR --calib calib.txt` | axis column per detector-row band (tilt) in the static scans; drift between helix frames one turn apart; the rolling shutter's row time (the calib line `row_time`) |
| `recon stripes --scroll DIR --calib calib.txt --cache DIR --out DIR/stripes.txt` | fixed-pattern column offsets (rings) of each part, for the default ring removal |
| `recon flatcal --scroll DIR --calib calib.txt --cache DIR --theta 0.909` | the flat state (end-flat weight, or time interpolation) that leaves the smallest ring step at the HA / TA overlap radii, from full slices at three heights; writes `<cache>/flatw.txt` |
| `recon flatchk --scroll DIR --calib calib.txt` | flat-field quality in the air columns along the helix (beam decay, refills, vertical-profile drift) |
| `recon roi --scroll DIR --calib calib.txt --out box.zarr --z0 Z --nz N [--x0 --y0 --nx --ny] --gpu 1` | a box of slices (float32 zarr, 1/cm; geometry in its attributes) |
| `recon vol ... --out X.zarr [--slab 32] [--minutes M]` | a volume or box as an 8-bit zarr, slab by slab, resumable |
| `recon need --scroll DIR --calib calib.txt --z0 Z --nz N` | the container files a box reads, and every dark and flat file |
| `recon pbconv --scroll DIR --out DIR [--band 32] [--list FILE]` | the scroll's projection tree in recon's own codec (pband, below); point `--scroll` at the new tree |
| `recon pbconv --scroll DIR --out DIR --raw ROOT [--step 0.5]` | ingest: pband containers from the raw detector frames at a step of 0.5 noise sigma (the default for every new ingest) |
| `recon bpbench`, `recon hbpcmp`, `recon decbench`, `recon pbtest`, `recon pbbench` | backprojection, decode and codec benchmarks |

`--scroll DIR` is a scroll's projection directory as `ultra proj` writes it (one sub-directory per acquisition part, e.g. `HA`, `TA`).

Every file recon writes is compressed; nothing new is written raw. Projections are pband containers. The volume (`vol`) is a u8 zarr v2
of 128^3 chunks in volcomp at q 1 (`"compressor": {"id": "volcomp", "q": 1}`; `--codec blosc` for blosc-zstd, `--q Q` for another
quantiser, 0 lossless), compressed on a writer thread while the device reconstructs the next slabs. PHerc0306B, 128 full slices: 0.86 GB
vs 6.67 GB blosc-zstd (10.0 GB raw); against the uncompressed u8 the split-half S/N changes by -0.0..-0.3 % (top shell -1..-3 %).
`recon zf32 --zarr X.zarr --out X.f32` reads a volume back through recon's reader to attenuation, for the harness. Every other array (`roi` boxes, `frame`,
`h5frames`, `zdump`, the cached mean darks and flats) is a zarr v2 array, blosc-zstd with a byte shuffle at the element size, its
chunks compressed in parallel (`src/zf.c`). A reconstructed float32 box is 82 % of raw (plain zstd: 92 %), and writing 1.2 GB of frames
takes about 3 s, decode included. Raw files written before are still read: the old `.f32` flat caches, and raw boxes through `tools/rvol.py`.
`rvol.load(path, shape)` reads either form, and `rvol.save` writes a zarr the same way recon does. `vol --blosc 0` is refused.

### Optional calibration lines and flags (12-21)

- `warp_u NAME c0 .. c9`, `warp_v NAME c0 .. c9`: the detector's distortion map (a cubic; basis in `src/prep.h`), undone while the parts are
  stitched. On two det3 scans it takes the misfit of held-out frames from 0.55 px (columns) and 0.25 px (rows) to under 0.1 px.
- `move NAME deg c0 c1 c2 v` (needs the warp lines; one line per knot, by the running angle, linear between): part NAME sees everything
  c0 + c1 cos(angle) + c2 sin(angle) columns and v rows further, because the object moved against the axis between the parts' scans.
  PHerc1218: 1.04 px at mid-height, 2.40 px (21 um) at the scan's end; PHerc0306B: 0.32 px at mid-height. Find it per frame, turn by
  turn: a fit that pools frames over a turn averages it away.
- `recon vol --flipy 1`: rows written in the published volumes' order (true handedness; without it our frame is a mirror image);
  recorded in `.zattrs`. `tools/e2e/e2e.sh` sets it.
- `recon vol --prefer NAME`: the overlap from one part alone, to check how the parts line up.
- `recon calib|stripes --files J0,J1`: from part of a scan, while the rest is still being fetched.
- `tools/e2e/e2e.sh`: `touch WORK/stop` ends the run after the slab in hand (exit 75); it prints the K0 to resume from.

## Projection codec (pband)

`src/pband.c`: the stored projections are pcodec cells (ultra's ingest kept them at a step of 1 noise sigma in the variance-stabilised
domain, not the raw u16). pband codes the same cells losslessly (every value decodes to the stored float), cut into independent bands
of 32 rows: a box decodes only the bands its rows reach, so a band costs in proportion to its rows (a 64-row band: 0.46-0.70 ns per
pixel of the whole frame wherever it sits, against 0.7-6.0 ns with pcodec, whose rows chain to the top of the frame). Per band: MED
on frame 0, then a least-squares predictor over 12 causal taps of the frame and the two before (weights per band), 56 residual tokens
coded with 4-way interleaved rANS under 16 residual contexts, one table per context per band. Size: PHerc0306B 2.342 bpp against
pcodec's 2.362 on one file, +0.1 % on others; PHerc0125 2.609 against 2.669. Containers (PBC1): the .upc's text header and the pband
stream; no HDF5 skeleton (the masters are copied as they are). `upc_read` reads X.h5.pbd where X.h5.upc is absent. `recon pbconv`
converts a tree, checking every converted file value for value against its source (`--requant K` merges K cells into one: coarser
steps from a converted tree, for evaluation). PHerc0306B, 128 full slices with `vol`: decode 2072 -> 1003 thread s (the window's
decode 55.6 -> 19.0 s), box time 160 -> 124 s. `--raw ROOT --step S` codes the raw frames at any step (pcodec's quantiser; at
the stored step it reproduces the stored cells exactly).

Size against accuracy (PHerc0306B, the 692 projection files the two evaluation boxes need; split halves of the outer papyrus box,
r 2640, 128 x 512 x 512 at Z0 -7064 (the z range the evaluation trees cover), and of the ink box, r 1430; S/N relative to 0.25 sigma;
the step in noise sigmas of the variance-stabilised domain; 3-D S/N in shells of 0.05-0.10 and 0.15-0.20 cyc/px, radial in-plane
0.18-0.25 cyc/px; dice: the winding surface model's split-half sheet agreement on the ink box, paired against 0.25 sigma):

| step | size vs 1 sigma | bits / pixel | outer 3-D S/N | outer radial 0.18-0.25 | ink 3-D S/N | ink radial 0.18-0.25 | dice |
|---|---|---|---|---|---|---|---|
| 0.25 | 178 % (115.6 GB) | ~4.2 | 1 / 1 | 1 | 1 / 1 | 1 | 0.9712 |
| 0.5 | 138 % (89.8 GB) | ~3.2 | -0.6 % / -0.7 % | -1.3 % | -0.5 % / -0.9 % | -1.0 % | -0.0003 |
| 1 (stored) | 100 % (65.1 GB) | 2.34 | -3.5 % / -3.6 % | -6.4 % | -3.1 % / -4.2 % | -4.6 % | -0.0004 |
| 2 | 68 % (44.0 GB) | ~1.6 | -13 % / -14 % | -22 % | -13 % / -15 % | -17 % | -0.0014 |
| 3 | 53 % | ~1.2 | (holder box: -25 % / -26 % tangential / radial at 0.03-0.08, -38 % radial at 0.18-0.25) | | | | |
| 4 | 45 % | ~1.05 | (holder box: -38 % / -38 %, -51 %) | | | | |

The papyrus curve matches the one first measured on the sample holder's wall (r 3450: 0.5 sigma -0.8 % to -1.6 %, 1 sigma -3.1 % to
-7.1 %). The signal is unchanged at every step (the loss is added noise). An ink model (v8-in) scores 0.25, 0.5, 1 and 2 sigma within
+-0.0011 AUC of each other on the ink box (all CIs include 0): it is saturated and does not rank the noise; the winding model's sheet
agreement moves only from 2 sigma. New ingests use 0.5 sigma (the default of `pbconv --raw`; user decision, 2026-12-11, confirmed on
papyrus): -0.5 to -1.3 % of S/N for +38 % of storage against 1 sigma, where 0.25 sigma would buy back that last 1 % for +29 % more.
Trees already stored at 1 sigma stay as they are (they lose 3-6 % of S/N).

## Pipeline (device path, `--gpu 1`)

CPU threads decode the projections (row bands only), flat-field them with darks and flats interpolated in time, normalise each frame
and row to the beam (`--norm`), and stitch the half-acquisition parts. The GPU does Paganin phase retrieval (own batched FFT),
unsharp mask (optional), -log, half-acquisition weighting and the ramp filter, collects per-slice sinograms (frames of one angular bin
from every helix turn merge into one row), filters across angles (`--theta`, the box blur of the rotation during each exposure), and
backprojects each slice in two levels (tiles of 32 px, angle groups bounded by a 0.2 px position error).

## Default recipe

- phase retrieval: Paganin with delta/beta 125, no unsharp mask (`--delta-beta 125 --ucoef 0`; 250 until 2026-12-14), with row
  interpolation Lanczos-3 (`--vinterp 3`; was linear) and an N2I model trained on halves of this recipe (`tools/n2i`). The sharpness
  rule (the user, 2026-12-14): edge width at or below the published volume's, then S/N by N2I. Edge width (px) and CNR, published /
  old (250 + its N2I) / new: PHerc0306B outer box 1.30 / 1.30, 32.1 / 1.03, 24.7; ink box 1.16 / 1.20, 50.7 / 0.96, 34.1;
  PHerc0125 outer box 1.13 / 1.06, 28.1 / 0.79, 21.0. `--vinterp 3` alone: split-half S/N +11..+25 % at 0.2-0.5 cyc/px, noise +4 %.
  delta/beta 60 (0.81 / 0.79 / 0.61 px, CNR 20.2 / 26.4 / 17.3) and `--mtf` (a notch and spike in the transfer at 0.3-0.5 cyc/px)
  were the other candidates
- z scale measured from the data (`recon calib`), not the nominal pixel size
- `--theta 0.909`: the exposure sweeps 0.909 angular bins (the masters' encoder deltas over the angular step)
- rolling shutter: detector rows are read out over ~0.65 of a frame, the later rows (larger index) first, so a row's angle is the frame's
  plus `row_time` x (row - middle) frames. Measured by `recon geom` from turn pairs (PHerc0306B -5.75e-4, PHerc0125 -5.67e-4 frames per
  row; 0306B's storage-ring injection dips give -5.35e-4 independently) and read from the calib line `row_time` (or `--row-time`).
  The sinogram modes put each row between its two nearest angular bins and widen `--theta` to cover that split (sqrt(W^2 + 2));
  `--bp 0` moves each sample exactly. The gain grows with the radius (the angular error moves a voxel by r x angle). Outer papyrus
  box (r 2640) against `--row-time 0`: tangential split-half S/N +6 % at 0.08-0.13 cyc/px and +28 % at 0.13-0.18, 3-D S/N +21 % at
  0.15-0.20, noise -8 %, the winding model's split-half dice +0.0019 +- 0.0004 and phase error -0.0022 +- 0.0006 (9 cubes). Ink box
  (r 1430): S/N within +-3 %, noise -1 %, winding and v8-in unchanged (AUC -0.0004, 95 % CI -0.0023..+0.0014). First measured on the
  holder's wall at r 3450: tangential S/N +7.5 % at 0.08-0.13, noise -6 %
- `--norm 1`: per-frame and per-row beam normalisation (storage-ring decay and refills; flats exist only at the start and end)
- ring removal: each part's fixed-pattern column offsets, measured once per scan with `recon stripes --out <cache>/stripes.txt`,
  removed from the flat-fielded projections (on by default when that file exists; `--destripe none` turns it off)
- helical weights: every view of a voxel weighs the same (`--taper 1`, the default; the old sin^2 taper over the turn overlap is
  `--taper 0`): split-half noise -1.8 % (PHerc0306B) and -1.35 % (PHerc0125), up to -5.6 % in overlap slices, no z seam change
- flats before against after: every command that opens a scan with two flat series compares their shapes and prints `WARNING: flats of part ..` when
  they differ by steps over 0.5 % (good pairs: 0.1 to 0.3 %): blending two flats that differ leaves broad ring bands. Look at both, then write the good
  one's weight (0 before, 1 after) to `<cache>/flatw.txt` BEFORE `calib`, `geom` and `stripes`: they read it too.
- flat state: measured per scan by `recon flatcal` into `<cache>/flatw.txt` (or set with `--flat-w W`; -1: flats interpolated in time
  between the start and end series). PHerc0125: end-flat weight 0.05 (rms ring step at the HA / TA overlap 0.0060 1/cm, against 0.050
  with end flats and 0.025 interpolated); PHerc0306B: interpolated (every state within 0.0003: its flats are static)
- phase-retrieval defaults of `roi` / `vol` are the recipe's (delta/beta 125, no unsharp mask, `--vinterp 3`)
- a shared GPU: `RECON_GPU_LOCK=FILE` holds an flock on FILE for each reconstructed box (slab), so other users of the card queue between
  them; `RECON_GPU_YIELD=FILE` waits before each box while FILE is younger than 10 minutes;
  `RECON_GPU_WAIT=SECONDS`: device memory that is refused is asked for again for that long (give it to one of the processes only)
- run report: `roi` and `vol` end with every stage's time against its floor (disk read bandwidth measured on the projection cache,
  the device's DRAM and host-to-device bandwidths measured by copies, FP32 peak from SMs x clock; byte or FLOP models per kernel), the
  device's idle gaps between calls, the slowest stage and a suggestion, then the same as machine-readable lines,
  `recon-remark v1 TAB layer TAB tier TAB key TAB est_ms TAB reason TAB fix` (tier 1: the stage that bounds the run; src/obs.h);
  `RECON_REMARKS=FILE` appends them to FILE. A 128 x 512 x 512 box of PHerc0306B (16,369 frames, 32 threads, RTX 5060 Ti): 42.6 s,
  decode-bound (27.4 s of wall; 31 GB of containers at 3 GB/s from the cache), device idle 30 %, sinogram accumulation 46x its floor
- `vol` decodes once per window of slices: the container files a window of whole slabs needs are decoded once into RAM (rows of
  the window's band plus the filters' margins, f32) and every slab of the window copies its rows from there, instead of decoding
  each frame again for each of the ~76 slabs its rows reach. `--window GB` (default half the RAM available at the start; 0: decode
  per slab) bounds it; the window is the most slabs that fit (PHerc0306B: 128 slices = 55 GB). Output as before (8 of 50.3 M u8
  voxels differ by 1, the device's summation order). The u8 slices are written a zarr chunk's depth (128 slices) at a time: slab-sized
  writes rewrote each 128-deep chunk once per slab (decompress, merge, recompress; 19 MB/s on whole slices). A slab is listed as
  done once its chunk block is written, so a stopped run redoes at most one block
- `vol --super 1` (the default with a window): the window holds filtered rows instead of decoded frames. A first pass phase
  retrieves and ramp-filters every frame the window's slices need once, for all of them (the window's band and its Paganin margins,
  not each slab's: 186 rows a frame instead of 8 x 74 for a 128-slice window), and sends each frame's filtered rows by DMA into pinned
  host memory (PHerc0306B: 67.7 GB for 128 full slices; pinned once per run, ~15 s). Each 16-slice slab then only accumulates its
  sinograms from those rows, frames in index order (deterministic sums), and backprojects. The u8 slices are written on a
  background thread while the next block is reconstructed. Output: 0.05 % of voxels differ by 1 u8 step from `--super 0` (the
  Paganin filter sees the window's band instead of the slab's; nothing differs by more); runs repeat bit for bit. PHerc0306B, 128
  full slices, RTX 5060 Ti on a loaded host: first pass 32-44 s, slabs 6.0-6.6 s each (backprojection 4.9 s), ~90 s a window
  against 153 s with `--super 0` (~3.1 h a full volume, was ~5.3 h on the same host load)
- `vol --prefetch 1` (the default with `--super`): after a window's first pass, the next window's frames are decoded into RAM on
  their own threads while this window's slabs run on the device (when they fit in the RAM then available less 16 GB), and the next
  first pass reads them instead of decoding. Two windows over 128 slices of PHerc0306B (`--window 50`: 80 + 48 slices): the second
  first pass 40.6 -> 17.0 s (its decode, 31.4 s, done during the slabs); output identical
- `vol` stages its u8 slices on disk, not in RAM: a 128-deep chunk block can only be written once its 128 slices exist, and holding
  them (twice: one block written while the next fills) took 2 x 10 GB on full slices. Each slab's rows are cut into bands of 128 and
  zstd-1 compressed into files of their own (`--stage DIR`, default `OUT.stage`, removed when empty at the end); once a block is
  complete a second thread reads it back band by band and writes the band's chunks, then deletes the files. RAM: two slab buffers
  (2.5 GB). Output identical (128 x 1024^2, slabs of 16 and 24)
- the window's filtered rows are held as IEEE half floats (converted on the device, half the bytes each way; `RECON_QWIN_F32=1`:
  floats): twice the window in the same RAM, so fewer windows and fewer Paganin margin rows decoded. 128 x 1024^2: 0.20 % of u8
  voxels differ by 1 from the float window (0.05 % of that from the larger window alone), none by more. PHerc0306B, 128 full
  slices under a 40 GB memory limit, the same loaded host: windows 4 x 32 -> 2 x 64 slices, frames decoded 180.6 k -> 151.0 k,
  run 108.8 -> 81.9 s (~2.8 h a full volume at that rate)
- `vol --overlap 1` (off by default): the next window's first pass on its own thread while this window's slabs run, its device work
  on a non-blocking stream of its own (the slabs stay on the default stream), so it runs beside the backprojection. Output
  identical at the same windows. 128 x 1024^2 (`--window 9`): run 57.5 -> 51.0 s. 128 full slices under 40 GB it loses: two live
  windows mean 48-slice windows instead of 64 (165.8 k frames decoded instead of 151.0 k), the first pass's kernels share the
  device with the backprojection's (its calls wait 28 s on their ring), and the cgroup sits at its limit (writes 190 MB/s):
  run 107.7 s against 66.1 s without it, back to back on the same host. Once the idle is gone the slabs' backprojection bounds
  the run (gpu.final 32 of 66 s)
- flat field, destriping, beam normalisation and stitching run on the device when the parts have no shear or row offset and the
  glare correction is off (`RECON_GPU_PREP=0`: on the host): the raw parts are uploaded from pinned buffers and the stitched rows
  go straight to phase retrieval. 32 x 1024^2 box of PHerc0306B: host prep 139 thread s -> 7, first pass 15.1 -> 10.7 s, upload
  7.5x -> 1.5x its floor (the first pass had uploaded from pageable buffers); 0.03 % of u8 voxels differ by 1 (float sums on the
  device, double on the host)
- two-level backprojection (src/hbp.cu): window columns decimated in pairs at os 2 (one floor per row for four pairs, two or three
  shared-memory reads per pair, branch-free: `RECON_HBP_PAIRS`, 0 the previous kernel) and the tile stage's floors on the FP32 pipe
  (bit-identical). 4096^2 phantom, P 13000: decimation 60.9 -> 45.0 ms, tiles 23.9 -> 16.8 ms; the voxels agree with the previous
  form to 1.2e-7 of the rms voxel. Its floor at the vol settings (8847^2, P 13000, tile 32, err 0.2 px, os 2): 9.5e10 window
  samples + 2.7e10 tile samples a slice, two shared-memory reads each, ~0.075 s a slice at the card's shared-memory bandwidth;
  measured 0.25 s a slice (0.37, then 0.31 before): the decimation's staging of the group's rows into shared memory is a warp per
  row (it had been an element per thread with a division each, as costly in instructions as half the sums), 224.6 -> 168.1 ms a
  slice at 8847^2, bit-identical (`RECON_HBP_DBG`: 1 no staging, 2 no sums, 4 no writes, 8 the previous staging; diagnostics); the tile
  stage's floor as u + 2^23 rounded down (u >= 0 there): tiles 79.6 -> 75.6 ms, bit-identical; the tile stage with the tile size a
  template constant (tile_t: its accumulators had been indexed at run time and lived in local memory, 54 % of its L1 sectors):
  tiles 76.5 -> 68.7 ms a slice, bit-identical (`RECON_HBP_TILEK=1`: tile_k); the decimation with per-row weights (fused multiply-adds, no per-sample selects; `RECON_HBP_PAIRS=4`: the selects): 169.4 -> 158.8 ms a slice, 169 of 33.5 M u8 voxels differ by 1. tile 64 by default (`RECON_HBP_T=32`: tile 32): hbp 227 -> 195 ms a slice, u8 rms error against the direct sum 0.89 -> 0.94. In the decimation ncu shows
  shared loads at 2.1-way bank conflicts (a warp spans ~3 tiles' runs of staged columns); padding each tile's threads to whole warps
  removes them but idles lanes and is slower at every pair width (pairs 4: 181 -> 338 ms). `tools/ncu/csbuild.sh` builds a glibc,
  dynamically linked recon that Nsight Compute can instrument (`tools/ncu/ncu.sh` runs it on chosen kernels); recon itself stays static
- projections over a slow network share: `RECON_UPC_CACHE=DIR` keeps a least-recently-used copy of the compressed containers there
  (`RECON_UPC_CACHE_GB`, default 120), so repeat runs over one region read a local disk
- then, on the 8-bit volume (`tools/ink/denoise_void.py`, `tools/ink/void2.py`): a linear Noise2Inverse filter fitted on the
  even / odd angular halves plus a bilateral filter at twice the measured noise, and void zeroing that keeps every connected
  material component larger than the largest cluster pure noise makes at the same threshold, with a 2-voxel margin around it.

## Tools

`tools/` holds the evaluation and analysis scripts used during development (registration against the published volumes, ink-box
scoring, renders along a segment mesh, the v8-in ink-model evaluation, the claim-region reconstruction and its renders). They are
plain Python / POSIX sh and take their locations from the environment:

| variable | meaning | default |
|---|---|---|
| `RECON_DATA` | working data: boxes, zarrs, fetched published chunks, renders | `data` |
| `RECON_WORK` | calibration cache, downloaded model weights, metadata | `work` |
| `PROJ_ROOT` | the projection containers (`ultra proj` output), one directory per scroll | `proj` |
| `RECON_TOOLS` | this repository's `tools/ink` (shell scripts) | the script's directory |
| `RECON_BIN` | the recon binary | `recon` |
| `PY` | Python with numpy (and torch, scipy, Pillow, opencv-python-headless where a script needs them) | `python3` |

The shell scripts that run GPU jobs take a lock file (`/tmp/ultra-train.0.lock`) and wait while `/tmp/ultra-card0.hold` exists,
the convention of the machine they were written on; change or remove that if you run elsewhere.

`tools/wind` scores reconstructions with models and against the published volume (numpy / scipy; the winding run needs nwc's
`examples/winding` and the scrollprize `winding_surface_model` checkpoint, see `wrun.sh`):

- winding metric: `mkzarr.py` lays boxes (split halves, their mean, or a published box) into one u8 zarr whose 192^3 model cubes sit
  inside each box, `wrun.sh` runs the winding surface model's dense heads over them (`winding volume --dump`, bf16, bit-identical from
  run to run), `wmetric.py` compares them per 160^3 cube core. The two numbers used to rank: the split-half Dice of the sheet masks
  (band >= 0.5; it falls with noise: x2 / x4 / x8 the stored noise -0.04 / -0.14 / -0.39 on an outer papyrus box, and rises slightly
  with blur) and `amb`, voxels with 0.2 <= band < 0.8 per sheet voxel on the full volume (it rises with blur: +0.03 / +0.06 / +0.12
  for 0.7 / 1.0 / 1.5 px). A variant must not lose on either. The winding numbering itself (phase agreement within half a wrap)
  is reported; the halves agree on 99.9-100 % of sheet voxels, so the stored noise is far from changing windings.
- published volume: `pubgrid.py` fetches the published PHerc0306B chunks and resamples them onto a box (z map, shifts by
  correlation), `pubcmp.py` splits the published box per frequency band into a linear filter of ours and a rest.
- `mtffit.py`: the detector MTF from the noise power spectrum of raw flat differences (Gaussian plus a white floor).

Evaluation boxes (PHerc0306B): the ink box (First Letters, r 1430 px) and an outer papyrus box (x0 -2350, y0 1350, Z0 -7096, 192 x
512 x 512, r 2640: the outer wraps and the scroll's edge). The box at x0 -3600, y0 600 (r 3450) used before 2026-12-11 for the codec
curve, the row time and the villa A/B tests lies on the sample holder's wall; the codec curve and the row time were measured again on
the papyrus boxes (above) and hold there.

### Ingest (`tools/ingest`)

`tools/ingest/ingest.sh PREFIX OUT [W]` builds a scan's local tree from the public open-data bucket (anonymous GETs, no credentials),
e.g. `ingest.sh PHerc0306B/projections/20250510062844 scans/PHerc0306B`. W workers each fetch the next raw HDF5 file, convert it
(`recon pbraw`: projections quantised at 0.5 sigma of the part's noise model, darks and flats lossless, all pband) and delete the raw
copy, so at most W raw files (0.6 GB each) exist at a time; masters are kept as zstd (`X.h5.zst`, which acq reads). The noise model
comes from each part's first dark and flat files (`recon pbnoise`: pcodec's pc_measure; PHerc0306B HA gives ultra's model exactly),
and a converted file decodes to the same values as `pbconv --raw` of the same frames. Workers wait while the file system has less
than `MINFREE_GB` (150) free; a rerun skips what is done; `OUT/.ingest/summary` has the throughput. It needs no GPU: run it for the
next scan while the current one reconstructs. Measured on the development machine: the bucket gives ~135 MB/s (8-16 parallel GETs, the internet
path's ceiling), so PHerc0306B's 2.5 TB of raw take ~5.2 h and become ~0.8 TB of pband (32 %); conversion is 6.6 s of one core per
100-frame file, far from limiting. The NAS's SFTP mount gives ~12 MB/s on uncached files whatever the parallelism.

### Grid scans of DLS I12 (`tools/dls`)

A scroll scanned at Diamond's beamline I12 lies in the open-data bucket as static 360 degree scans on a grid (three positions across, 8 to 20
heights), each an NXtomo master (`NNNNNN.nxs`) and one HDF5 file of plain 16-bit frames (`pco1-NNNNNN.hdf`, 42 GB). One height is a directory for
`recon --scroll`, read by `src/nx.c`:

    python3 tools/dls/fetch.py URL_DIR SCAN.json ROW DIR 256:1900      # the lit rows of one height, into sparse files; goes on where it stopped
    python3 tools/dls/warp.py DIR CACHE/calib.txt                      # the optics' distortion, the parts' places, the axis
    recon rings --scroll DIR --calib CACHE/calib.txt --cache CACHE     # each detector pixel's own offset over the whole turn
    recon vol --scroll DIR --calib CACHE/calib.txt --cache CACHE --out X.zarr --z0 .. --nz .. --turn DEG
    python3 tools/dls/overlap.py A.u8 B.u8 NZ NY NX X0 Y0              # how two heights lie against each other, from the slices both have

Pixels that saturate in the flats are bridged along the row, and rows outside the beam repeat the nearest lit one. The lens bends the image by
up to 13 rows at the corners (PHerc0842, March 2025): with one radial distortion for all three positions 0.08 to 0.13 px are left over
between the views. `make GPU=860` builds for a card older than the default (sm_86), `GPU=890` for an RTX 40.

A whole scroll:

    python3 tools/dls/quick.py URL_DIR SCAN.json OUT                             # a coarse slice of every height, from 0.2 GB each: the box to take, the axis
    ROW=1400 AXIS2=495,530 python3 tools/dls/quick.py URL_DIR SCAN.json OUT.1400 # the same at another detector row, and at 1800: a scroll can bulge between slices
    python3 tools/dls/region.py WORK X0,NX,Y0,NY OUT OUT.1400 OUT.1800           # how near the case comes to the box; which blocks of each height are worth writing
    python3 tools/dls/grid.py URL_DIR SCAN.json WORK --box X0,NX,Y0,NY --axis C  # everything, height after height, into WORK/vol/0
    python3 tools/dls/finish.py WORK OUT_DIR --scroll NAME --url URL_DIR         # the pyramid, zarr v3, the metadata, a README

`grid.py` fetches and measures the next height while it reconstructs this one, and masks and joins the one before; it needs some 400 GB of disk
and one card (`--window GB`: the memory `vol` takes, 48 of 240 GB here), and goes on where it broke. Where the lab jack was moved between two
parts of a scan (SCAN.json's subscans), the height after it is looked for with `coarse.py` first; `--skip N` leaves out a height that adds nothing. It stops when papyrus reaches the
box's side: then the box was too small, and what is outside is lost.

What is measured stays: WORK/keep holds the place and the mask of every height, written once and never over (another value stops the run). The disk is
never filled: a fetch waits, between two frames, while less than 40 GB are left. Only `letgo.py` deletes a height's volume, and only when the
next height is joined to it, the join has read its layers back from the disk and found them as it wrote them up to the packing (WORK/check.txt),
104 slices of each overlap, of both heights, are in WORK/keep without loss, and `letgo.py WORK --seen N` has said of both that somebody looked
at WORK/maskN.png. Blocks far outside a mask go as soon as that is said.
`thin.py WORK` packs what is finished of the half level while the scroll is still being made, and deletes it: a scroll of 17 heights
needs some 40 GB less then.
Where a scroll's end lies as crumbs in melted film, the mask can cut papyrus: `mend.py WORK HEIGHT F0 F1` lets it grow there, through what is not
even plastic, into a second mask; `zjoin --z0 --n` then writes the layers once more, before the height is deleted.

Each height is laid on the one before by the slices both have (shift, turn, magnification, place along z: a z shift of 0.72 slices measured and
taken away left 0.004). A tilt is measured too but not taken away: in PHerc1455 it is under 0.03 mrad between the heights of one part and 1.4 mrad
where the lab jack was moved, 4 slices at the scroll's edge; there the two are blended over 64 slices instead of all they have in common. `mask.py` tells the scroll from its printed case (as bright, but even) and from the film between them (as thin as a sheet, but
alone); its pictures, WORK/maskN.png, are worth a look. `recon zjoin` blends the heights through the masks, and turns the whole half round about
x: z against the detector's rows and y down is the published I12 volumes' orientation and handedness (raw slices of PHerc0172 laid over its
published volume; here `vol` without `--flipy`, which would mirror it).

### Denoising (`tools/n2i`, Noise2Inverse)

A 3-D U-Net trained per scan to map one half of the projections' reconstruction to the other (`vol --split 2 --part 0|1`: the
same structure, independent noise and view aliasing), then run once over the finished volume. It lives in nwc
(`examples/n2i`: train, infer, and `volume`, which reads vol's u8 zarr and writes a u8 zarr of the same shape, window and
attributes). `tools/n2i/train.sh DIR MODEL [vol options]` makes the halves of 12 boxes and trains (width 24, 30000 steps by default:
the best measured; `N2I_WIDTH=16 STEPS=15000` the fast one); `tools/n2i/run.sh VOL.zarr [OUT.zarr]` denoises a volume (`N2I_MODEL`, the
`n2i` binary as `N2I`). Air tiles (input all <= 110 u8 levels) are kept as they were. `--blend B` adds back B of the high band of
what the net removed (off by default: it lowered split-half S/N).
Measured on PHerc0306B (`tools/qual`, equal dose, split-half S/N over 3-D shells 0.05-0.40 cyc/px against the plain halves):
width 16 +30 / +41 / +62 / +136 / +89 % (dense box), +9 / +15 / +29 / +114 / +227 % (outer box), edge width unchanged (1.20 /
1.30 px); width 24 +37 / +50 / +74 / +175 / +139 % and +12 / +19 / +34 / +137 / +253 %; width 32 +42 / +56 / +87 / +172 / +161 % and
+12 / +20 / +39 / +163 / +270 %; trained twice as long (30000 steps), width 16 +42 / +54 / +78 / +170 / +143 % and
+14 / +22 / +40 / +177 / +330 %, width 24 (the default) +48 / +60 / +83 / +200 / +219 % and +16 / +24 / +45 / +195 / +312 %.
Blend-back 0.25 costs 1-12 % in the low and middle shells (it helps only the top shell of the dense box), so it stays off. BM4D at the same dose gets about 60 % of
the gain at 1e5 voxels/s; fp8 activations lose 37-42 % of the top shell's S/N and are not used. One pass over the full volume is as
good as denoising each half (checked on a 4-way split). The FSC against the published volumes falls in the top shells after
denoising: they were reconstructed from the same projections, so part of their noise is ours. Throughput: 128 full slices in 91 s
(width 16, an RTX 5060 Ti, 128 x 512 x 512 tiles, 53 % skipped, reads and writes beside the device), ~3.1 h for a whole PHerc0306B
volume; the kernels are at 2-3.5x their floors (the trilinear upsampling as matmuls, the small-output 3^3 convs).

### Quality measures (`tools/qual`)

recon is judged by two headline numbers: the split-half S/N per frequency band (two reconstructions from the even and the odd
projections; in-plane tangential / radial sectors and 3-D shells, Tukey-windowed) and the Fourier shell correlation of the full
volume against the published reconstruction of the same scan. Everything else is a diagnostic.

- `qual.sh DIR VAR [vol options]` reconstructs the split halves of three benchmark boxes of PHerc0306B with `vol --split 2 --part 0|1
  --f32 FILE` (the production path): `d` dense wrap (the First Letters ink box, r ~1430 px, 256 x 512 x 256), `o` outer papyrus with
  sheet edges (x0 -2350, y0 1350, Z0 -7064, 128 x 512 x 512, r ~2640), `a` air outside the holder (x0 -4150, y0 600, r ~4100).
- `qual.py BOX LABEL=prefix ... [--pub P.npy:z0] [--direct LABEL]` prints, per variant: the split-half S/N per band and its change
  against the first label; the FSC against the published volume (`tools/wind/pubgrid.py` output, registered again to each variant by
  sub-voxel phase correlation, since geometry changes move the image); and diagnostics: the split-half
  FSC 0.143 crossing, noise sd in air and papyrus (half the halves' difference), papyrus/air contrast and CNR, the edge width across
  sheet surfaces (contrast over the edges' gradient, the gradient taken as the halves' dot product so noise does not shorten it),
  rings and streaks (the structure both halves share in air: the ring part is its radial profile about the axis), the u8 window's
  use, and with `--direct` each variant's error against the exact direct backprojection (`--bp 1`) of the same recipe.
- `qpng.py` writes before / after crops (the middle slice of each variant, a 2x zoom below).

`vol` itself ends its run report with image diagnostics from its u8 output: the share of voxels clipped at 0 and 255, the levels
holding 0.1-99.9 % of voxels, the entropy; air and papyrus split per slab by Otsu's threshold (means, air sd, contrast, CNR); and
rings, the rms of the air pixels' radial profile about the axis on each slab's middle slice less its 15-px running mean.

`tools/ultra-*.diff` are changes recon needed in ultra; both are merged there and in `src/ultra`.

## Licence

MIT, see `LICENSE`.

## Tried, not in the default

Each judged by eye against the default on the same crops, with split-half checks where a step could invent structure.

- `recon mbir` (SIRT, smoothed TV with the weight chosen by angular cross-validation, exposure-blur model) on a box: no gain on held-out
  angles over the FBP, no visible difference, about 200x the FBP's time
- learned blurry-direction sharpening (a filter fitted from split halves): the learned gain stays within 0.96-1.06, so nothing beyond `--theta`
- `--rot` (resampling rotation correction): its apparent gain was resampling blur
- ideas from nanorecon and Gureyev et al. 2026 (`tools/qual`, 2026-12-13; 3-D split-half S/N, shells 0.05-0.40; edge width; FSC
  against both published volumes, the 2025 one and the 2026-12-02 vctomo one): Keys interpolation in the backprojection (`--interp 1`):
  sharper (edge 1.18 -> 1.14 / 1.29 -> 1.23 px) and noisier (+10-12 %), S/N +0.4..+2 % on the dense box but -0.6..-13 % on the outer
  one, FSC top shell +0.01-0.02. Finer angular bins (`--fine 1`, close to backprojecting each exposure at its own angle): S/N +3..+10 %
  in the top two shells, +0..+2 % below, noise -4..-5 %, edges +0.01-0.03 px, FSC within 0.01; it runs outside the super-slab
  window, so it costs a volume's speed: an option until the window supports it. After N2I (0306B boxes d / o, 2026-12-18) the gain shrinks to S/N +0.5..+1.5 % in the low and mid
  shells, span flat / +0.014, frc and line .34-.44 up on d and down on o, for +40 % backprojection time: `--fine 1` stays opt-in
  (final re-runs), V0 is the e2e default. The MTF deconvolution `--mtf 1.0,0.5` and the reduced-delta/beta NRT recipe also lose after
  N2I (top-shell S/N -25 % / span -0.05) The paper's reduced delta/beta with a Tikhonov
  deconvolution of the detector MTF (`--delta-beta 160 --mtf 1.15,0.1`): edges 0.82 / 0.89 px, noise x1.8-1.9, S/N -3 % below
  0.2 cyc/px and +3..+12 % above, FSC top shell -0.05: a sharper operating point, not a better one by our two measures
- the half-acquisition stitch seam (HA and TA overlap at r ~1895-2317 px from the axis): rings there 0.0002-0.0003 1/cm (5 % of the
  voxel noise), and no level step common to all directions: nothing to correct
- angle count (`tools/qual`, parts of a K-way split): a split part holds 13000/K views and an 8847-px slice needs ~13,900, so above
  ~0.47 / K cyc/px each part also carries view aliasing; split-half S/N halves per halving of the data only below that limit. The
  halves themselves alias above ~0.23 cyc/px, so the top two shells' split-half S/N are lower bounds for the full volume's
- flats, normalisation, cupping and the u8 window (`tools/qual`, 2026-12-13; PHerc0306B):
  start flats only (`--flat-w 0`), end flats only (`--flat-w 1`) and the default time interpolation give the same S/N (within 0.2 %),
  FSC against the published volume, rings and air artifacts: the flats are static to photon noise. `--norm 0` (no per-frame beam
  normalisation): S/N and FSC equal; it moves the levels (air -0.0024 -> -0.0005 1/cm, papyrus +0.002) and doubles the slice-to-slice
  level wander in air (sd over z 0.00004 -> 0.00008 1/cm at r 4100), so `--norm 1` stays. Cupping: on a full slab the papyrus median
  is 0.103 / 0.104 / 0.107 1/cm at r 0-800 / 800-1600 / 1600-2400 px (+3.5 % from the centre to the outer wraps, which may be real
  density); no beam-hardening correction. The u8 window -0.08 .. 0.27 1/cm (vol's default picks the 0.05 / 99.95 % points, -0.083 ..
  0.269 on that slab) clips 0.05 % of voxels at each end, all air noise below and inclusions above 2.5x papyrus (nothing in papyrus or
  ink's range); its step is 0.22 of the voxel noise, so quantisation adds 0.4 % of the noise variance. A tighter -0.04 .. 0.22 would
  only take that to 0.22 % while clipping 1 % of air and 0.27 % at the top: the window stays
- centre and tilt (`tools/qual`, 2026-12-11): the stored axis is the best of -0.5 / 0 / +0.5 px on the dense box (tangential S/N
  -1..-6 % either side); the outer box prefers +0.5 by +0.2..+5.6 % tangentially; today's re-measured offset and axis (+0.79 px) lose
  2-21 % in the top shells. `--tilt` (recon geom: ~7e-4 px per row) is now a phase ramp in the ramp filter, not a linear
  interpolation along the rows (that low-passed them: noise -11 %, edge width +0.04 px, so its S/N numbers were smoothing). As a
  shift alone, +7e-4 helps the outer box (3-D S/N +10..+15 % at 0.15-0.30 cyc/px, from a low base) and costs the dense one
  (-1..-4 %); -7e-4 the reverse on the outer box; 3.5e-4 is near neutral. The boxes disagree, so no tilt is the default
- detector distortion (villa's polynomial map): beyond a plane, HA against TA and opposite views agree to 0.07-0.11 px rms, so there is
  nothing to map. The plane itself, a shear of TA against HA of 1.7e-3 (0306B) / 2.1e-3 (0125) columns per row and a 0.3-row offset, is
  measured by `recon calib` (written as comments; `--shear 1` makes them live lines that the stitch applies): no split-half gain at
  r 3450 px, and resampling TA costs up to 21 % of its radial signal at 0.25-0.35 cyc/px
- Paganin delta/beta 125 / 500 against 250 (PHerc0306B ink and outer papyrus boxes, 2026-12-11): 125 loses everywhere (3-D split-half
  S/N -1..-2 %, winding Dice -0.002, v8-in AUC -0.025, 95 % CI -0.046..-0.004). 500 is a near tie: S/N +1-2 %, Dice +0.001, `amb`
  +0.012 +- 0.007 (outer) / -0.004 +- 0.002 (ink), v8-in -0.002 (n.s.), and the sheet front face 9 % wider (12-02); 250 stays
  Re-measured with `tools/qual` (2026-12-11/13): split-half S/N per band moves little with delta/beta (3-D shells, 125 / 500 / 1000
  against 250: -0.1..-2.5 % / +0.1..+2.9 % / +0.3..+5.7 %, the same on PHerc0125's outer box: -0.5..-1.9 % / +0.3..+2.4 %), and the FSC
  against the published volume not at all (within 0.01): a stronger Paganin filter trades resolution for noise almost one for one.
  The edge width across sheet surfaces says what is traded: 0.96 / 1.18 / 1.48 / 1.85 px on the dense box (0.80 / 1.04 / 1.37 px on
  PHerc0125), noise 0.0102 / 0.0064 / 0.0038 / 0.0022 1/cm. 250 stayed for both scans until the sharpness rule of 2026-12-14 (now 125, see Default recipe)
- `--mtf SIGMA,NSR` (villa's mtf_paganin: Paganin times (1 + n) M / (M^2 + n), M a Gaussian MTF; device path): the detector MTF
  measured from raw flats is sigma 1.15 px with a white floor of 0.34 (`tools/wind/mtffit.py`; HA and TA alike, rows 1.2 / columns
  1.1 px). With nsr 0.1 / 0.03: 3-D S/N at 0.2-0.4 cyc/px +13 % / -6..+9 % but -1..-4 % below 0.2, winding Dice -0.007 / -0.015,
  `amb` +0.037 / +0.026 (less decisive sheets), v8-in AUC -0.036 / -0.037 (CIs exclude 0): an option, not the default

