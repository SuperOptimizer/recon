#!/bin/sh
RECON_DATA=${RECON_DATA:-data}; RECON_WORK=${RECON_WORK:-work}; PROJ_ROOT=${PROJ_ROOT:-proj}; RECON_TOOLS=${RECON_TOOLS:-$(dirname "$0")}
PY=${PY:-python3}; RECON_BIN=${RECON_BIN:-recon}; RECON_SRC=${RECON_SRC:-.}
# Wiener angular filter: the ink box first (its band nu 0.45-0.5 holds only noise), then the outer box with that noise
${RECON_TOOLS}/hold7.sh I3w
TN=$(grep -o "theta Wiener: noise [0-9.e+-]*" ${RECON_DATA}/ink/out/I3w.log | awk '{print $4}')
echo "noise from the ink box: $TN"
TN=$TN ${RECON_TOOLS}/hold7.sh P3w
