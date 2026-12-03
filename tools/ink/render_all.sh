#!/bin/sh
RECON_DATA=${RECON_DATA:-data}; RECON_WORK=${RECON_WORK:-work}; PROJ_ROOT=${PROJ_ROOT:-proj}; RECON_TOOLS=${RECON_TOOLS:-$(dirname "$0")}
PY=${PY:-python3}; RECON_BIN=${RECON_BIN:-recon}; RECON_SRC=${RECON_SRC:-.}
# zarrs for the remaining variants, renders along the mesh for both boxes, composed panels
PY=${PY}
K=${RECON_WORK}/ink
O=${RECON_DATA}/render
$PY -I $K/mkzarr.py box ${RECON_DATA}/ink/out/I3t.f32 ${RECON_DATA}/ink/box.npy $O/I3t.zarr -0.0625 0.302
INKBOX=b2 $PY -I $K/mkzarr.py box ${RECON_DATA}/ink/out/B1.f32 ${RECON_DATA}/ink/box_b2.npy $O/B1.zarr -0.0625 0.302
INKBOX=b2 $PY -I $K/mkzarr.py box ${RECON_DATA}/ink/out/B3.f32 ${RECON_DATA}/ink/box_b2.npy $O/B3.zarr -0.0625 0.302
$K/render.sh 2420,3460,140,480 9253,3347,3124 ink I3t
C2=$(python3 -I $K/crop.py ${RECON_DATA}/ink/box_b2.npy)
echo "box 2 crop $C2"
$K/render.sh $C2 9160,2840,3514 b2 B1 B3
python3 -I $K/compose.py ink published V1 V3 I3t
python3 -I $K/compose.py b2 published B1 B3
