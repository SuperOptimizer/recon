#!/bin/sh
RECON_DATA=${RECON_DATA:-data}; RECON_WORK=${RECON_WORK:-work}; PROJ_ROOT=${PROJ_ROOT:-proj}; RECON_TOOLS=${RECON_TOOLS:-$(dirname "$0")}
PY=${PY:-python3}; RECON_BIN=${RECON_BIN:-recon}; RECON_SRC=${RECON_SRC:-.}
O=${RECON_DATA}/ink/out
cd ${RECON_DATA}/ink || exit 1
nice -n 10 taskset -c 0-7,16-31 python3 -I ${RECON_TOOLS}/inkscore.py ink published=x V1=$O/V1.f32 V3=$O/V3.f32 V3t=$O/I3tn.f32 Q500=$O/Q500.f32 Q250g=$O/Q250g.f32
nice -n 10 taskset -c 0-7,16-31 python3 -I ${RECON_TOOLS}/inkscore.py b2 published=x V1=$O/B1.f32 V3=$O/B3.f32 V3t=$O/B3t.f32 Q500=$O/B500.f32 Q250g=$O/B250g.f32
