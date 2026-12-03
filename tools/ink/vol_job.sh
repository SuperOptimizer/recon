#!/bin/sh
RECON_DATA=${RECON_DATA:-data}; RECON_WORK=${RECON_WORK:-work}; PROJ_ROOT=${PROJ_ROOT:-proj}; RECON_TOOLS=${RECON_TOOLS:-$(dirname "$0")}
PY=${PY:-python3}; RECON_BIN=${RECON_BIN:-recon}; RECON_SRC=${RECON_SRC:-.}
# one card-0 hold of the claim-region reconstruction (V3 + theta + norm, measured z), resumable
cd ${RECON_DATA}/claim || exit 1
RECON_THREADS=8 nice -n 10 taskset -c 0-7,16-31 ./recon.bin vol --scroll ${PROJ_ROOT}/PHerc0306B \
  --cache ${RECON_WORK}/cache/0306B --calib ${RECON_WORK}/cache/0306B/calib.txt --out ${RECON_DATA}/claim/claim.zarr \
  --z0 -5775 --nz 1386 --x0 -1360 --y0 -184 --nx 2702 --ny 2134 --slab 32 --lo -0.0625 --hi 0.302 --blosc 0 \
  --delta-beta 250 --ucoef 0 --theta 0.909 --norm 1 --minutes 25 >> ${RECON_DATA}/claim/vol.log 2>&1
