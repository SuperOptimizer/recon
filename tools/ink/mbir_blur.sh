#!/bin/sh
RECON_DATA=${RECON_DATA:-data}; RECON_WORK=${RECON_WORK:-work}; PROJ_ROOT=${PROJ_ROOT:-proj}; RECON_TOOLS=${RECON_TOOLS:-$(dirname "$0")}
PY=${PY:-python3}; RECON_BIN=${RECON_BIN:-recon}; RECON_SRC=${RECON_SRC:-.}
# MBIR stage A, a 4-slice timing / sanity run on the ink box (middle slices), card 0 under the hold rules
while :; do
  while [ -e /tmp/ultra-card0.hold ]; do sleep 30; done
  CUDA_VISIBLE_DEVICES=0 flock -E 75 -w 60 /tmp/ultra-train.0.lock systemd-run --user --scope -q -p MemoryMax=24G -p MemorySwapMax=0 \
    taskset -c 0-7,16-31 env RECON_THREADS=8 nice -n 10 ${RECON_DATA}/ink/recon11.bin mbir --scroll ${PROJ_ROOT}/PHerc0306B \
    --cache ${RECON_WORK}/cache/0306B --calib ${RECON_WORK}/cache/0306B/calib.txt --out ${RECON_DATA}/ink/out/mbirB --blur 0.909 \
    --z0 -5357 --nz 1 --x0 -1300 --y0 566 --nx 256 --ny 512 --delta-beta 250 --ucoef 0 --iters 30 --betas 0,0.3,1,3,10 > ${RECON_DATA}/ink/out/mbirB.log 2>&1
  rc=$?
  [ $rc -ne 75 ] && exit $rc
done
