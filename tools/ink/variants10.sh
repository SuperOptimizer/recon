#!/bin/sh
RECON_DATA=${RECON_DATA:-data}; RECON_WORK=${RECON_WORK:-work}; PROJ_ROOT=${PROJ_ROOT:-proj}; RECON_TOOLS=${RECON_TOOLS:-$(dirname "$0")}
PY=${PY:-python3}; RECON_BIN=${RECON_BIN:-recon}; RECON_SRC=${RECON_SRC:-.}
# second batch: theta-filter variants on the ink box (I*), the outer-winding box (O*), a second First Letters box (B*)
R=${RECON_DATA}/ink/recon10.bin
O=${RECON_DATA}/ink/out
W=0.909   # exposure sweep in angular bins: mrsrot_delta / step = 0.02517 / 0.027692 (masters)
IB="--z0 -5469 --nz 256 --ny 512 --nx 256 --x0 -1300 --y0 566"
OB="--z0 -7064 --nz 128 --ny 512 --nx 512 --x0 -3600 --y0 600"
MB="--z0 -7064 --nz 128 --ny 512 --nx 512 --x0 -584 --y0 -311"
PB="--z0 -7064 --nz 128 --ny 512 --nx 512 --x0 2808 --y0 -887"
BB="--z0 -5558 --nz 192 --ny 512 --nx 512 --x0 -910 --y0 1073"
V1="--delta-beta 1000 --ucoef 4 --bp 2"
V3="--delta-beta 250 --ucoef 0 --bp 2"
for v in "$@"; do
  case $v in
    I1t) a="$IB $V1 --theta $W";; I3t) a="$IB $V3 --theta $W";;
    O1) a="$OB $V1";; O3) a="$OB $V3";; O3r) a="$OB $V3 --rot 0.00069";; O3t) a="$OB $V3 --theta $W";;
    B1) a="$BB $V1";; B3) a="$BB $V3";;
    P1) a="$PB $V1";; P3) a="$PB $V3";; P3t) a="$PB $V3 --theta $W";;
    N0) a="--z0 -7004 --nz 8 --ny 1024 --nx 1024 --x0 -512 --y0 -512 $V3 --theta $W";; N1) a="--z0 -7004 --nz 8 --ny 1024 --nx 1024 --x0 -512 --y0 -512 $V3 --theta $W --destripe ${RECON_DATA}/out/stripes.txt";;
    PS0) a="$PB $V3 --split 2 --part 0";; PS1) a="$PB $V3 --split 2 --part 1";; PS0t) a="$PB $V3 --theta $W --split 2 --part 0";; PS1t) a="$PB $V3 --theta $W --split 2 --part 1";;
    B3t) a="$BB $V3 --theta $W";; B500) a="$BB --delta-beta 500 --ucoef 0 --bp 2 --theta $W";; B250g) a="$BB $V3 --theta $W --gpm 1";;
    I3w) a="$IB $V3 --theta $W --theta-wiener 1";; P3w) a="$PB $V3 --theta $W --theta-wiener 1 --theta-noise $TN";;
    Q125) a="$IB --delta-beta 125 --ucoef 0 --bp 2 --theta $W";; Q500) a="$IB --delta-beta 500 --ucoef 0 --bp 2 --theta $W";;
    Q250g) a="$IB --delta-beta 250 --ucoef 0 --bp 2 --theta $W --gpm 1";; Q500g) a="$IB --delta-beta 500 --ucoef 0 --bp 2 --theta $W --gpm 1";; Q1000g) a="$IB --delta-beta 1000 --ucoef 0 --bp 2 --theta $W --gpm 1";;
    S0) a="$IB $V3 --theta $W --split 2 --part 0";; S1) a="$IB $V3 --theta $W --split 2 --part 1";;
    R3t) a="--z0 -2700 --nz 128 --ny 512 --nx 512 --x0 -584 --y0 -311 $V3 --theta $W";; R3tn) a="--z0 -2700 --nz 128 --ny 512 --nx 512 --x0 -584 --y0 -311 $V3 --theta $W --norm 1";;
    I3tn) a="$IB $V3 --theta $W --norm 1";; M3tn) a="$MB $V3 --theta $W --norm 1";; P3tn) a="$PB $V3 --theta $W --norm 1";;
    M1) a="$MB $V1";; M3) a="$MB $V3";; M3t) a="$MB $V3 --theta $W";;
  esac
  RECON_THREADS=8 nice -n 10 $R roi --scroll ${PROJ_ROOT}/PHerc0306B --cache ${RECON_WORK}/cache/0306B \
    --calib ${RECON_WORK}/cache/0306B/calib.txt --out $O/$v.f32 --gpu 1 $a > $O/$v.log 2>&1
  tail -1 $O/$v.log
done
