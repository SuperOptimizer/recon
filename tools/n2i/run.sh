#!/bin/sh
# Noise2Inverse denoising of a finished vol output (nwc's examples/n2i, one pass over the whole volume): VOL.zarr -> OUT.zarr (default
# VOL.n2i.zarr), the same shape, chunks, window and attributes; air tiles (all <= 110 u8 levels) kept as they were (N2I_BLEND: a
# fraction of the high band of what the net removed added back; 0 by default). usage: run.sh VOL.zarr [OUT.zarr]   env: N2I (the n2i binary), N2I_MODEL (the scan's
# checkpoint, train.sh), N2I_WIDTH (16), N2I_BLEND (0). Run it under the GPU lock (gpurun). PHerc0306B, width 16, RTX 5060 Ti:
# 128 full slices in 91 s (reads and writes overlapped), ~3.1 h a volume.
V=${1%/}; O=${2:-${V%.zarr}.n2i.zarr}
[ -n "$N2I_MODEL" ] || { echo "run.sh: set N2I_MODEL"; exit 2; }
export NWC_GEMM=${NWC_GEMM:-bf16}
${N2I:-n2i} volume "$N2I_MODEL" "$V" "$O" --width ${N2I_WIDTH:-16} --blend ${N2I_BLEND:-0}
