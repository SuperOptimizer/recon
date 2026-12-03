#!/bin/sh
RECON_DATA=${RECON_DATA:-data}; RECON_WORK=${RECON_WORK:-work}; PROJ_ROOT=${PROJ_ROOT:-proj}; RECON_TOOLS=${RECON_TOOLS:-$(dirname "$0")}
PY=${PY:-python3}; RECON_BIN=${RECON_BIN:-recon}; RECON_SRC=${RECON_SRC:-.}
# run the ink-box variants named in $@ (V1..V6) one after another; called under the card-0 lock
R=${RECON_DATA}/ink/recon.bin
O=${RECON_DATA}/ink/out
mkdir -p $O
for v in "$@"; do
  case $v in
    V1) a="--delta-beta 1000 --ucoef 4 --bp 2";;
    V2) a="--delta-beta 1000 --ucoef 0 --bp 2";;
    V3) a="--delta-beta 250 --ucoef 0 --bp 2";;
    V4) a="--delta-beta 250 --ucoef 4 --bp 2";;
    V5) a="--delta-beta 0 --ucoef 0 --bp 2";;
    V6) a="--delta-beta 1000 --ucoef 4 --bp 1";;
    G1) a="--delta-beta 1000 --ucoef 4 --bp 2 --rows-per-mm 115.740741";;
    G2) a="--delta-beta 1000 --ucoef 4 --bp 2 --tilt 0.000690";;
    G2m) a="--delta-beta 1000 --ucoef 4 --bp 2 --tilt -0.000690";;
    G2a) a="--delta-beta 1000 --ucoef 4 --bp 2 --rot 0.000690";;
  esac
  RECON_THREADS=8 nice -n 10 $R roi --scroll ${PROJ_ROOT}/PHerc0306B --cache ${RECON_WORK}/cache/0306B \
    --calib ${RECON_WORK}/cache/0306B/calib.txt --out $O/$v.f32 --z0 -5469 --nz 256 --ny 512 --nx 256 --x0 -1300 --y0 566 \
    --gpu 1 $a > $O/$v.log 2>&1
  tail -1 $O/$v.log
done
