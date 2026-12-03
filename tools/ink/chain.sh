#!/bin/sh
RECON_DATA=${RECON_DATA:-data}; RECON_WORK=${RECON_WORK:-work}; PROJ_ROOT=${PROJ_ROOT:-proj}; RECON_TOOLS=${RECON_TOOLS:-$(dirname "$0")}
PY=${PY:-python3}; RECON_BIN=${RECON_BIN:-recon}; RECON_SRC=${RECON_SRC:-.}
# card-0 holds back to back until every slab of the claim region is written (44 slabs of 32 slices)
while :; do
  n=0
  [ -f ${RECON_DATA}/claim/claim.zarr/recon_slabs.txt ] && n=$(wc -l < ${RECON_DATA}/claim/claim.zarr/recon_slabs.txt)
  [ "$n" -ge 44 ] && break
  while [ -e /tmp/ultra-card0.hold ]; do sleep 30; done
  CUDA_VISIBLE_DEVICES=0 flock -E 75 -w 60 /tmp/ultra-train.0.lock systemd-run --user --scope -q -p MemoryMax=24G -p MemorySwapMax=0 sh ${RECON_DATA}/claim/vol_job.sh
  sleep 20
done
echo "claim region done"
