#!/bin/sh
RECON_DATA=${RECON_DATA:-data}; RECON_WORK=${RECON_WORK:-work}; PROJ_ROOT=${PROJ_ROOT:-proj}; RECON_TOOLS=${RECON_TOOLS:-$(dirname "$0")}
PY=${PY:-python3}; RECON_BIN=${RECON_BIN:-recon}; RECON_SRC=${RECON_SRC:-.}
# published chunks for the outer box inside the mask (z 7658..7785, rows 4800..5311, cols 7232..7743)
D=${RECON_DATA}/pub/l0
for z in 59 60; do for y in 37 38 39 40 41; do for x in 56 57 58 59 60; do
  [ -f $D/$z.$y.$x ] || curl -s -f -o $D/$z.$y.$x "https://vesuvius-challenge-open-data.s3.us-east-1.amazonaws.com/PHerc0306B/volumes/20250521133212-8.640um-1.2m-116keV-masked.zarr/0/$z/$y/$x" || echo "miss $z $y $x"
done; done; done
