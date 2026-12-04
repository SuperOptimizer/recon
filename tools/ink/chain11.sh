#!/bin/sh
RECON_DATA=${RECON_DATA:-data}; RECON_WORK=${RECON_WORK:-work}; PROJ_ROOT=${PROJ_ROOT:-proj}; RECON_TOOLS=${RECON_TOOLS:-$(dirname "$0")}
PY=${PY:-python3}; RECON_BIN=${RECON_BIN:-recon}; RECON_SRC=${RECON_SRC:-.}
${RECON_TOOLS}/hold9.sh PS0 PS1 PS0t PS1t
