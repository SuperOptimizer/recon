#!/bin/sh
RECON_DATA=${RECON_DATA:-data}; RECON_WORK=${RECON_WORK:-work}; PROJ_ROOT=${PROJ_ROOT:-proj}; RECON_TOOLS=${RECON_TOOLS:-$(dirname "$0")}
PY=${PY:-python3}; RECON_BIN=${RECON_BIN:-recon}; RECON_SRC=${RECON_SRC:-.}
# published level-0 chunks along the claim mesh (list from claimchunks.py), plain GETs, skipping ones already here
B=https://vesuvius-challenge-open-data.s3.us-east-1.amazonaws.com/PHerc0306B/volumes/20250521133212-8.640um-1.2m-116keV-masked.zarr/0
D=${RECON_DATA}/pub/l0
while read z y x; do
  [ -f $D/$z.$y.$x ] || [ -f $D/$z.$y.$x.none ] || curl -s -f -o $D/$z.$y.$x "$B/$z/$y/$x" || touch $D/$z.$y.$x.none
done < ${RECON_DATA}/claim/pubchunks_crops.txt
