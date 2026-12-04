#!/bin/sh
RECON_DATA=${RECON_DATA:-data}; RECON_WORK=${RECON_WORK:-work}; PROJ_ROOT=${PROJ_ROOT:-proj}; RECON_TOOLS=${RECON_TOOLS:-$(dirname "$0")}
PY=${PY:-python3}; RECON_BIN=${RECON_BIN:-recon}; RECON_SRC=${RECON_SRC:-.}
# one card-0 hold for the variants in $@: waits while ssl-a-2's priority hold file exists, then tries the lock for 60 s at a time,
# rechecking the hold before every try (CARDS.txt)
while :; do
  while [ -e /tmp/ultra-card0.hold ]; do sleep 30; done
  CUDA_VISIBLE_DEVICES=0 flock -E 75 -w 60 /tmp/ultra-train.0.lock systemd-run --user --scope -q -p MemoryMax=24G -p MemorySwapMax=0 \
    taskset -c 0-7,16-31 sh ${RECON_TOOLS}/variants10.sh "$@"
  rc=$?
  [ $rc -ne 75 ] && exit $rc
done
