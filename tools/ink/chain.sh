#!/bin/sh
RECON_DATA=${RECON_DATA:-data}; RECON_WORK=${RECON_WORK:-work}; PROJ_ROOT=${PROJ_ROOT:-proj}; RECON_TOOLS=${RECON_TOOLS:-$(dirname "$0")}
PY=${PY:-python3}; RECON_BIN=${RECON_BIN:-recon}; RECON_SRC=${RECON_SRC:-.}
# the remaining ink-box variants in two card-0 holds of about 24 and 18 minutes
${RECON_TOOLS}/hold.sh V4 V5 V6 G1
${RECON_TOOLS}/hold.sh G2 G2m G2a
