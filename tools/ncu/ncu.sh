#!/bin/sh
# tools/ncu/ncu.sh OUT KERNELS N RECON-ARGS...: Nsight Compute on recon's kernels whose names match the regex KERNELS (the first N
# launches), with the glibc build OUT/recon (tools/ncu/csbuild.sh): the details page to OUT/ncu-<first word of KERNELS>.txt and the
# stalls by SASS instruction to .sass.csv. GPU sharing: wrap it, e.g. nwc's scripts/gpurun.sh sh tools/ncu/ncu.sh ...
set -e
O=$1 K=$2 C=$3
shift 3
NCU=${NCU:-$(ls -d /opt/nvidia/nsight-compute/*/ncu 2>/dev/null | tail -1)}
[ -x "$NCU" ] || NCU=ncu
F=$O/ncu-$(echo "$K" | sed 's/[^A-Za-z0-9_].*//')
"$NCU" --target-processes application-only -k "regex:$K" -c "$C" --set full --import-source no -o "$F" -f "$O/recon" "$@"
"$NCU" -i "$F.ncu-rep" --page details > "$F.txt"
"$NCU" -i "$F.ncu-rep" --page source --csv --print-source sass > "$F.sass.csv"
echo "ncu: $F.ncu-rep, $F.txt, $F.sass.csv"
