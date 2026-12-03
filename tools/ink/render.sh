#!/bin/sh
RECON_DATA=${RECON_DATA:-data}; RECON_WORK=${RECON_WORK:-work}; PROJ_ROOT=${PROJ_ROOT:-proj}; RECON_TOOLS=${RECON_TOOLS:-$(dirname "$0")}
PY=${PY:-python3}; RECON_BIN=${RECON_BIN:-recon}; RECON_SRC=${RECON_SRC:-.}
# CT along the First Letters mesh over a crop: max over depths 8..11 and depth 10, for published and our variants (box zarrs @ offset)
# usage: render.sh CROP OFFSET TAG VARIANT...
U=${RECON_DATA}/render/ultra.bin
M=${RECON_DATA}/ink/dl/mesh
C=${RECON_DATA}/render/canvas.zarr
PUB=https://vesuvius-challenge-open-data.s3.us-east-1.amazonaws.com/PHerc0306B/volumes/20250521133212-8.640um-1.2m-116keV-masked.zarr/0
O=${RECON_DATA}/render
crop=$1; off=$2; tag=$3; shift 3
nice -n 10 $U meshview --mesh $M --level 0 --canvas $C --crop $crop --vol $PUB --t 8:11 --out $O/${tag}_published_max.png
nice -n 10 $U meshview --mesh $M --level 0 --canvas $C --crop $crop --vol $PUB --t 10:10 --out $O/${tag}_published_d10.png
for v in "$@"; do
  nice -n 10 $U meshview --mesh $M --level 0 --canvas $C --crop $crop --vol $O/$v.zarr@$off --t 8:11 --out $O/${tag}_${v}_max.png
  nice -n 10 $U meshview --mesh $M --level 0 --canvas $C --crop $crop --vol $O/$v.zarr@$off --t 10:10 --out $O/${tag}_${v}_d10.png
done
