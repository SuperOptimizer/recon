#!/bin/sh
RECON_DATA=${RECON_DATA:-data}; RECON_WORK=${RECON_WORK:-work}; PROJ_ROOT=${PROJ_ROOT:-proj}; RECON_TOOLS=${RECON_TOOLS:-$(dirname "$0")}
PY=${PY:-python3}; RECON_BIN=${RECON_BIN:-recon}; RECON_SRC=${RECON_SRC:-.}
# card-0 hold for the v8-in line predictions (waits for the stacks, then for the priority hold file)
while [ ! -f ${RECON_DATA}/claim/stacks/line2_dv2.npy ]; do sleep 30; done
while :; do
  while [ -e /tmp/ultra-card0.hold ]; do sleep 30; done
  CUDA_VISIBLE_DEVICES=0 flock -E 75 -w 60 /tmp/ultra-train.0.lock nice -n 10 taskset -c 0-7,16-31 python3 -I ${RECON_TOOLS}/claimv8_2.py
  rc=$?
  [ $rc -ne 75 ] && exit $rc
done
