#!/bin/sh
RECON_DATA=${RECON_DATA:-data}; RECON_WORK=${RECON_WORK:-work}; PROJ_ROOT=${PROJ_ROOT:-proj}; RECON_TOOLS=${RECON_TOOLS:-$(dirname "$0")}
PY=${PY:-python3}; RECON_BIN=${RECON_BIN:-recon}; RECON_SRC=${RECON_SRC:-.}
# box-2 variants for the ink-model score, then the score itself (waits for chain9's Wiener runs through the lock)
${RECON_TOOLS}/hold8.sh B3t B500 B250g
${RECON_TOOLS}/hold_eval.sh
