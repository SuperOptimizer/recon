#!/bin/sh
RECON_DATA=${RECON_DATA:-data}; RECON_WORK=${RECON_WORK:-work}; PROJ_ROOT=${PROJ_ROOT:-proj}; RECON_TOOLS=${RECON_TOOLS:-$(dirname "$0")}
PY=${PY:-python3}; RECON_BIN=${RECON_BIN:-recon}; RECON_SRC=${RECON_SRC:-.}
O=${RECON_DATA}/ink/out
cd ${RECON_DATA}/ink || exit 1
nice -n 10 taskset -c 0-7,16-31 python3 -I ${RECON_TOOLS}/inkscore.py ink G1=$O/G1.f32 I3w=$O/I3w.f32
