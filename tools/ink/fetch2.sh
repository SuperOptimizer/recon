#!/bin/sh
RECON_DATA=${RECON_DATA:-data}; RECON_WORK=${RECON_WORK:-work}; PROJ_ROOT=${PROJ_ROOT:-proj}; RECON_TOOLS=${RECON_TOOLS:-$(dirname "$0")}
PY=${PY:-python3}; RECON_BIN=${RECON_BIN:-recon}; RECON_SRC=${RECON_SRC:-.}
D=${RECON_DATA}/pub/ink
for z in 71 72 73; do for y in 22 23 24 25 26; do for x in 27 28 29 30 31; do
  [ -f $D/$z.$y.$x ] || curl -s -f -o $D/$z.$y.$x "https://vesuvius-challenge-open-data.s3.us-east-1.amazonaws.com/PHerc0306B/volumes/20250521133212-8.640um-1.2m-116keV-masked.zarr/0/$z/$y/$x" || echo "miss $z $y $x"
done; done; done
