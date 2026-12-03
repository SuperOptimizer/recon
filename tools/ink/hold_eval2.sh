#!/bin/sh
RECON_DATA=${RECON_DATA:-data}; RECON_WORK=${RECON_WORK:-work}; PROJ_ROOT=${PROJ_ROOT:-proj}; RECON_TOOLS=${RECON_TOOLS:-$(dirname "$0")}
PY=${PY:-python3}; RECON_BIN=${RECON_BIN:-recon}; RECON_SRC=${RECON_SRC:-.}
# card-0 hold for the ink-model score: box 1 and box 2 variants
while :; do
  while [ -e /tmp/ultra-card0.hold ]; do sleep 30; done
  CUDA_VISIBLE_DEVICES=0 flock -E 75 -w 60 /tmp/ultra-train.0.lock sh ${RECON_TOOLS}/run_eval2.sh
  rc=$?
  [ $rc -ne 75 ] && exit $rc
done
