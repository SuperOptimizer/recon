#!/bin/sh
# recon's quality harness (evaluation only). qual.sh DIR VAR [vol options...]: the split halves of the benchmark boxes for one variant
# (the default recipe plus the options), as raw f32 beside vol's u8: DIR/VAR_B_0.f32, DIR/VAR_B_1.f32 for each box B:
#   d  dense wrap: the First Letters ink box, r ~1430 (Z0 -5469, 256 x 512 x 256)
#   o  outer papyrus: the scroll's outer wraps and sheet edges, r ~2640 (Z0 -7064, 128 x 512 x 512)
#   c  centre: 1024^2 about the rotation axis (Z0 -7064, 32 slices): rings (full annuli; papyrus averages out over 360 deg)
#   e  PHerc0125 outer papyrus, r ~2910 (Z0 9936, 128 x 512 x 512; set TREE and CACHE to that scroll's)
#   a  air: outside the holder, r ~4100 (Z0 -7064, 128 x 512 x 256): rings, streaks, air noise (its artifact numbers are the meaningful ones)
# Then: qual.py (the measures; headline split-half S/N and FSC against the published volume), qpng.py (crops). Run it under the GPU
# lock. Env: RB (recon binary), TREE (projection tree, default $PROJ_ROOT/PHerc0306B), CACHE (calibration cache, $RECON_WORK/cache/0306B), CALIB ($CACHE/calib.txt), BOXES ("d o a"), SPLIT (2: halves; K: parts 0 and 1 of K, for dose studies).
D=$1; V=$2; shift 2
RB=${RB:-recon}
TREE=${TREE:-${PROJ_ROOT:-proj}/PHerc0306B}
C=${CACHE:-${RECON_WORK:-work}/cache/0306B}
CALIB=${CALIB:-$C/calib.txt}
export CUDA_DEVICE_ORDER=PCI_BUS_ID RECON_THREADS=${RECON_THREADS:-16}
mkdir -p "$D" || exit 1
for b in ${BOXES:-d o a}; do
  case $b in
    d) g="--z0 -5469 --nz 256 --ny 512 --nx 256 --x0 -1300 --y0 566";;
    o) g="--z0 -7064 --nz 128 --ny 512 --nx 512 --x0 -2350 --y0 1350";;
    a) g="--z0 -7064 --nz 128 --ny 512 --nx 256 --x0 -4150 --y0 600";;
    c) g="--z0 -7064 --nz 32 --ny 1024 --nx 1024 --x0 -512 --y0 -512";;
    e) g="--z0 9936 --nz 128 --ny 512 --nx 512 --x0 -2900 --y0 -256";;   # PHerc0125 (TREE, CACHE of that scroll)
    *) echo "qual: no box $b"; exit 2;;
  esac
  for h in 0 1; do
    o=$D/${V}_${b}_$h
    [ -s $o.f32 ] && continue
    rm -rf $o.zarr
    $RB vol --scroll $TREE --cache $C --calib $CALIB --theta 0.909 --lo -0.08 --hi 0.27 $g --split ${SPLIT:-2} --part $h --out $o.zarr --f32 $o.f32 "$@" > $o.log 2>&1
    echo "qual: $V $b$h rc $? $(grep -c . $o.log) lines; $(grep 'run report' $o.log)"
    rm -rf $o.zarr
  done
done
