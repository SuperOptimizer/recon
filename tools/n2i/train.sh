#!/bin/sh
# Noise2Inverse model for one scan (evaluation and production; nwc's examples/n2i does the work): the two halves of the projections
# (vol --split 2 --part 0|1 --f32) for 12 boxes of 128 x 256 x 256 spread over the scroll, then n2i train on the pairs.
# usage: train.sh DIR MODEL [vol options: --scroll --cache --calib ...]   env: RB (recon), N2I (n2i), N2I_WIDTH (24), STEPS (30000),
#        BOXES ("Z0 X0 Y0" per line: box origins in the reconstruction frame; the default suits PHerc0306B's eval trees)
# Run it under the GPU lock (gpurun). PHerc0306B: ~12 min of reconstruction, 25 min of training at width 24, 30000 steps (RTX 5060 Ti).
D=$1; M=$2; shift 2
RB=${RB:-recon}; N2I=${N2I:-n2i}
mkdir -p "$D" || exit 1
BOXES=${BOXES:-"-7064 -1500 -1500
-7064 500 -2000
-7064 1500 -500
-7064 -2500 -300
-7064 800 800
-7064 -800 1800
-7064 1800 1200
-7064 -300 -800
-5469 0 0
-5469 1200 -1200
-5469 -2000 -1000
-5469 600 1500"}
i=0; L=""
echo "$BOXES" | while read z x y; do
  for h in 0 1; do
    o=$D/t${i}_$h
    [ -s $o.f32 ] && continue
    rm -rf $o.zarr
    $RB vol "$@" --z0 $z --nz 128 --ny 256 --nx 256 --x0 $x --y0 $y --split 2 --part $h --out $o.zarr --f32 $o.f32 > $o.log 2>&1 || { echo "train: vol failed: $o.log"; exit 1; }
    rm -rf $o.zarr
  done
  i=$((i + 1))
done || exit 1
L=$(ls $D/t*_0.f32 | sed 's/_0\.f32$//')
$N2I train $M ${STEPS:-30000} 128,256,256 $L --width ${N2I_WIDTH:-24}
