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

## Main commands

| command | what it does |
|---|---|
| `recon info --scroll DIR` | the acquisition as the BLISS masters describe it (parts, scans, angles, z, timing) |
| `recon calib --scroll DIR --out calib.txt` | part offsets, rotation axis and z scale (detector rows per mm of stage travel), measured from the projections |
| `recon geom --scroll DIR --calib calib.txt` | axis column per detector-row band (tilt) in the static scans; drift between helix frames one turn apart; the rolling shutter's row time (the calib line `row_time`) |
| `recon stripes --scroll DIR --calib calib.txt --cache DIR --out DIR/stripes.txt` | fixed-pattern column offsets (rings) of each part, for the default ring removal |
| `recon flatcal --scroll DIR --calib calib.txt --cache DIR --theta 0.909` | the flat state (end-flat weight, or time interpolation) that leaves the smallest ring step at the HA / TA overlap radii, from full slices at three heights; writes `<cache>/flatw.txt` |
| `recon flatchk --scroll DIR --calib calib.txt` | flat-field quality in the air columns along the helix (beam decay, refills, vertical-profile drift) |
| `recon roi --scroll DIR --calib calib.txt --out box.f32 --z0 Z --nz N [--x0 --y0 --nx --ny] --gpu 1` | a box of slices (float32, 1/cm) |
| `recon vol ... --out X.zarr [--slab 32] [--minutes M]` | a volume or box as an 8-bit zarr, slab by slab, resumable |
| `recon need --scroll DIR --calib calib.txt --z0 Z --nz N` | the container files a box reads, and every dark and flat file |
| `recon pbconv --scroll DIR --out DIR [--band 32] [--list FILE]` | the scroll's projection tree in recon's own codec (pband, below); point `--scroll` at the new tree |
| `recon pbconv --scroll DIR --out DIR --raw ROOT [--step 0.5]` | ingest: pband containers from the raw detector frames at a step of 0.5 noise sigma (the default for every new ingest) |
| `recon bpbench`, `recon hbpcmp`, `recon decbench`, `recon pbtest`, `recon pbbench` | backprojection, decode and codec benchmarks |

`--scroll DIR` is a scroll's projection directory as `ultra proj` writes it (one sub-directory per acquisition part, e.g. `HA`, `TA`).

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

Size against accuracy (PHerc0306B, the 714 projection files of two evaluation regions; split-half S/N of an outer-winding box,
128 x 512 x 512, relative to 0.25 sigma; the step in noise sigmas of the variance-stabilised domain):

| step | size vs 1 sigma | bits / pixel | S/N 0.03-0.08 cyc/px (tangential / radial) | radial S/N 0.18-0.25 cyc/px |
|---|---|---|---|---|
| 0.25 | 178 % | ~4.2 | 1 / 1 | 1 |
| 0.5 | 138 % | ~3.2 | -0.8 % / -1.0 % | -1.3 % |
| 1 (stored) | 100 % | 2.34 | -3.2 % / -3.8 % | -6.1 % |
| 2 | 68 % | ~1.6 | -13 % / -14 % | -21 % |
| 3 | 53 % | ~1.2 | -25 % / -26 % | -38 % |
| 4 | 45 % | ~1.05 | -38 % / -38 % | -51 % |

The signal is unchanged at every step (the loss is added noise). An ink model (v8-in) scores every step within +-0.01 AUC: it is
saturated and does not rank the noise. New ingests use 0.5 sigma (the default of `pbconv --raw`; user decision, 2026-12-11): -1 % of
S/N for +38 % of storage against 1 sigma. Trees already stored at 1 sigma stay as they are (they lose 3-7 % of S/N).

## Pipeline (device path, `--gpu 1`)

CPU threads decode the projections (row bands only), flat-field them with darks and flats interpolated in time, normalise each frame
and row to the beam (`--norm`), and stitch the half-acquisition parts. The GPU does Paganin phase retrieval (own batched FFT),
unsharp mask (optional), -log, half-acquisition weighting and the ramp filter, collects per-slice sinograms (frames of one angular bin
from every helix turn merge into one row), filters across angles (`--theta`, the box blur of the rotation during each exposure), and
backprojects each slice in two levels (tiles of 32 px, angle groups bounded by a 0.2 px position error).

## Default recipe

- phase retrieval: Paganin with delta/beta 250, no unsharp mask (`--delta-beta 250 --ucoef 0`)
- z scale measured from the data (`recon calib`), not the nominal pixel size
- `--theta 0.909`: the exposure sweeps 0.909 angular bins (the masters' encoder deltas over the angular step)
- rolling shutter: detector rows are read out over ~0.65 of a frame, the later rows (larger index) first, so a row's angle is the frame's
  plus `row_time` x (row - middle) frames. Measured by `recon geom` from turn pairs (PHerc0306B -5.75e-4, PHerc0125 -5.67e-4 frames per
  row; 0306B's storage-ring injection dips give -5.35e-4 independently) and read from the calib line `row_time` (or `--row-time`).
  The sinogram modes put each row between its two nearest angular bins and widen `--theta` to cover that split (sqrt(W^2 + 2));
  `--bp 0` moves each sample exactly. PHerc0306B outer windings (r 3450 px): tangential split-half S/N +7.5 % at 0.08-0.13 cyc/px,
  noise -6 %; ink box 2 AUC +0.005 (95 % CI +0.001..+0.010), box 1 unchanged
- `--norm 1`: per-frame and per-row beam normalisation (storage-ring decay and refills; flats exist only at the start and end)
- ring removal: each part's fixed-pattern column offsets, measured once per scan with `recon stripes --out <cache>/stripes.txt`,
  removed from the flat-fielded projections (on by default when that file exists; `--destripe none` turns it off)
- helical weights: every view of a voxel weighs the same (`--taper 1`, the default; the old sin^2 taper over the turn overlap is
  `--taper 0`): split-half noise -1.8 % (PHerc0306B) and -1.35 % (PHerc0125), up to -5.6 % in overlap slices, no z seam change
- flat state: measured per scan by `recon flatcal` into `<cache>/flatw.txt` (or set with `--flat-w W`; -1: flats interpolated in time
  between the start and end series). PHerc0125: end-flat weight 0.05 (rms ring step at the HA / TA overlap 0.0060 1/cm, against 0.050
  with end flats and 0.025 interpolated); PHerc0306B: interpolated (every state within 0.0003: its flats are static)
- phase-retrieval defaults of `roi` / `vol` are the recipe's (delta/beta 250, no unsharp mask)
- a shared GPU: `RECON_GPU_LOCK=FILE` holds an flock on FILE for each reconstructed box (slab), so other users of the card queue between
  them; `RECON_GPU_YIELD=FILE` waits before each box while FILE is younger than 10 minutes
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
| `PY` | Python with numpy (and torch, scipy, Pillow where a script needs them) | `python3` |

The shell scripts that run GPU jobs take a lock file (`/tmp/ultra-train.0.lock`) and wait while `/tmp/ultra-card0.hold` exists,
the convention of the machine they were written on; change or remove that if you run elsewhere.

`tools/ultra-*.diff` are changes recon needed in ultra; both are merged there and in `src/ultra`.

## Licence

MIT, see `LICENSE`.

## Tried, not in the default

Each judged by eye against the default on the same crops, with split-half checks where a step could invent structure.

- `recon mbir` (SIRT, smoothed TV with the weight chosen by angular cross-validation, exposure-blur model) on a box: no gain on held-out
  angles over the FBP, no visible difference, about 200x the FBP's time
- learned blurry-direction sharpening (a filter fitted from split halves): the learned gain stays within 0.96-1.06, so nothing beyond `--theta`
- `--rot` (resampling rotation correction): its apparent gain was resampling blur
- detector distortion (villa's polynomial map): beyond a plane, HA against TA and opposite views agree to 0.07-0.11 px rms, so there is
  nothing to map. The plane itself, a shear of TA against HA of 1.7e-3 (0306B) / 2.1e-3 (0125) columns per row and a 0.3-row offset, is
  measured by `recon calib` (written as comments; `--shear 1` makes them live lines that the stitch applies): no split-half gain at the
  outer windings, and resampling TA costs up to 21 % of its radial signal at 0.25-0.35 cyc/px
