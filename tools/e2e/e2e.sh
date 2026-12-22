#!/bin/sh
# tools/e2e/e2e.sh: one scan end to end, UNMASKED (2026-12-18: the papyrus-mass mask mask1756 cut outer papyrus layers of PHerc1482p;
# masking is now a separate, reviewed step on the kept unmasked volume, e.g. the wrap envelope). Per slab K of 1024 slices (128 more
# each side: N2I's 32-slice halo and FBP's range-end levels): FBP of rows YB..YB+NY (--frame 1) into /dev/shm (gpurun), N2I of the
# core with volcomp q 1 in the same pass (--zr, gpurun), its chunk dirs moved into OUT.zarr. KEEPF=DIR keeps each FBP slab
# (DIR/f<K>.zarr, moved in the background) for mask making; delete them by exact path when the mask is done.
# Then mask (A) (tools/e2e/maska.py) into OUT_A_q1.zarr unless MASK=none.
# FLIPY (1, since 2026-12-21): rows run down as in the published volumes, true handedness (vol --flipy); 0: the mirrored frame of the
# eight volumes made before. YB counts rows of the written frame.
# FBPDRV=libcuda runs FBP on libcuda (set by itself when nvrm refuses a frame buffer over 32 GB).
# usage: S=STAGE C=CACHE ZLO= ZHI= YB= NY= HALF=(n-1)/2 [D=WORK] [KEEPF=DIR] [GPU=0/1 with GPURUN_OWNER=recon: one scan per GPU] e2e.sh OUT.zarr [K0 K1]
# Stop at a slab boundary (hand the GPU over): touch WORK/stop; the run ends after the slab in hand ("e2e: STOPPED", exit 75), with the
# next slab's finished FBP kept. Resume: the same command with K0 = the slab it names. Its masked volume is then a separate step (MASK=none).
# machine paths (binaries, model, scratch, gpurun) from tools/e2e/local.env (gitignored; local.env.example lists them)
[ -f "${RECON_LOCAL:-$(dirname $0)/local.env}" ] && . "${RECON_LOCAL:-$(dirname $0)/local.env}"
: ${RECON_SCRATCH:=${TMPDIR:-/tmp}/recon} ${RECON_PY:=python3} ${RECON_FRAME_BIN:=recon} ${RECON_N2I:=n2i} ${RECON_N2I_MODEL:?set RECON_N2I_MODEL (local.env)} ${RECON_GPURUN:?set RECON_GPURUN (local.env)}
export RECON_FRAME_BIN RECON_N2I_MODEL RECON_PREFLIGHT NWC_CACHE NWC_MCC VCCODEC_DIR
F=$1; : ${S:?} ${C:?} ${ZLO:?} ${ZHI:?} ${YB:?} ${NY:?} ${HALF:?}
CORE=${CORE:-1024}; K0=${2:-0}; K1=${3:-$(( (ZHI - ZLO) / CORE ))}
P=/dev/shm/recon-e2e-$(basename $F .zarr); [ "${PIPE:-1}" = 1 ] && P=$RECON_SCRATCH/fbp-$(basename $F .zarr); D=${D:-$RECON_SCRATCH/e2e-$(basename $F .zarr)}; mkdir -p $P $D; [ -n "$KEEPF" ] && mkdir -p $KEEPF
GR=${GR:-$RECON_GPURUN}; N2I=${N2IB:-$RECON_N2I}
cat > $D/fbp.sh <<'EOS'
unset RECON_GPU_LOCK RECON_GPU_YIELD; export CUDA_DEVICE_ORDER=PCI_BUS_ID RECON_THREADS=16
[ -z "$RECON_PREFLIGHT" ] || sh $RECON_PREFLIGHT || exit 3
rm -rf $OUT; exec /usr/bin/time -f "%e s wall, %M KB" $RECON_FRAME_BIN vol --scroll $S --cache $C --calib $C/calib.txt \
  --theta 0.909 --z0 $Z0 --nz $NZ --y0 $(echo "$YB - $HALF" | bc) --ny $NY --frame 1 --lo -0.25 --hi 0.50 --codec blosc --flipy ${FLIPY:-1} --out $OUT $FBPX
EOS
cat > $D/n2i.sh <<'EOS'
unset RECON_GPU_LOCK RECON_GPU_YIELD; export CUDA_DEVICE_ORDER=PCI_BUS_ID
[ -z "$RECON_PREFLIGHT" ] || sh $RECON_PREFLIGHT || exit 3
export NWC_GEMM=bf16 NWC_STORE_BF16=${NWC_STORE_BF16:-100} NWC_TUNE=cached NWC_SEARCH=cached N2I_CODEC=volcomp ${N2I_TILE:+N2I_TILE=$N2I_TILE}
rm -rf $OUT; exec $N2I volume $RECON_N2I_MODEL $IN $OUT --width 24 --below 95 --zr $M,$NC $X
EOS
T0=$(date +%s); echo "e2e: start $(date)"
# PIPE=1 (default): on the scan's GPU, FBP of slab k+1 (CPU decode-bound) runs while N2I of slab k does, both gpurun -c (shared:
# N2I NWC_VRAM N2IVRAM 9000M, FBP 6000M and --slab FBPSLAB, 4: 5.6 GB on the device for a full-width scan, 8.4 at 8, byte-identical); FBP slabs then go to the fast drive (two live per scan; /dev/shm too small for
# two scans). A shared FBP or N2I that fails is run again exclusively. PIPE=0: the old sequential loop.
geom() { s=$(( ZLO + $1 * CORE )); z0=$(( s - 128 > ZLO ? s - 128 : ZLO )); m=$(( s - z0 )); ce=$(( s + CORE - 1 < ZHI ? s + CORE - 1 : ZHI ))
  nc=$(( ce - s + 1 )); z1=$(( ce + 128 < ZHI ? ce + 128 : ZHI )); nz=$(( z1 - z0 + 1 )); }
fin() {   # slab $1 done: its FBP kept or deleted, the N2I core's chunk dirs into F
  fk=$1; geom $fk; rm -f $P/f$fk.ok
  if [ -n "$KEEPF" ]; then echo "$z0" > $P/f$fk.zarr/z0.txt; nice -n 19 mv $P/f$fk.zarr $KEEPF/ & else rm -rf $P/f$fk.zarr; fi
  if [ ! -s $F/.zarray ]; then mkdir -p $F
    sed "s/\"shape\": *\[[0-9]*,/\"shape\": [$((ZHI - ZLO + 1)),/" $D/n$fk.zarr/.zarray > $F/.zarray; cp $D/n$fk.zarr/.zattrs $F/.zattrs
  fi
  for j in $(seq $((m / 128)) $(( (m + nc + 127) / 128 - 1 ))); do [ -d $D/n$fk.zarr/$j ] && mv $D/n$fk.zarr/$j $F/$(( (s - ZLO) / 128 + j - m / 128 )); done
  rm -rf $D/n$fk.zarr
}
# ROI=1 (default, coordinator 12-19 after the 1585p slab 5 test): the case is found on each FBP slab (maska MASKA_K4OUT: K4 keep and
# F4 foam zone on the 1/4 grid, every 4th slice), N2I runs only inside K4 | F4 dilated 36 voxels (n2i --mask; bit-identical there), and
# mask (A) uses those case masks (MASKA_K4). On 1585p slab 5 the masked volume was byte-identical to full N2I's (6082 of 6082 chunks,
# 10.93 G kept voxels) with N2I 881 vs 1451 s. The unmasked final then holds denoised data only inside the case plus that margin.
k4() {   # slab $1: its case masks from its FBP slab, $D/k4_$1.npz and $D/k4_$1_n2i.npy
  MASKA_K4OUT=$D/k4_$1.npz $RECON_PY -I $(dirname $0)/maska.py $P/f$1.zarr $D/k4x ${MASKT:-112} ${MASKJ:-3} > $D/k4_$1.log 2>&1
}
fbp() {   # slab $1 [x: exclusive]; a finished one left by a stopped run is used again (its .ok mark names the geometry)
  geom $1; fbptag="$z0 $nz $YB $NY $HALF $S ${FLIPY:-1}"
  [ "$(cat $P/f$1.ok 2>/dev/null)" = "$fbptag" ] && [ -s $P/f$1.zarr/.zarray ] && { echo "e2e: FBP $1 kept from the stopped run"; return 0; }
  rm -f $P/f$1.ok; fbprun "$@" && echo "$fbptag" > $P/f$1.ok; fbprc=$?
  [ "$1" = "$K0" ] && grep "^WARNING: flats" $D/fbp$1.log   # shown in the run's own log
  return $fbprc
}
fbprun() {
  if [ "${PIPE:-1}" = 1 ] && [ "$2" != x ]; then
    NWC_VRAM=6000M sh $GR -g ${GPU:-recon} -c -e 3600 env ${FBPDRV:+MCUDA_DRIVER=$FBPDRV} S=$S C=$C HALF=$HALF Z0=$z0 NZ=$nz YB=$YB NY=$NY OUT=$P/f$1.zarr FBPX="--slab ${FBPSLAB:-4}" sh $D/fbp.sh > $D/fbp$1.log 2>&1
  else sh $GR -g ${GPU:-recon} -e 3600 env ${FBPDRV:+MCUDA_DRIVER=$FBPDRV} S=$S C=$C HALF=$HALF Z0=$z0 NZ=$nz YB=$YB NY=$NY OUT=$P/f$1.zarr sh $D/fbp.sh > $D/fbp$1.log 2>&1; fi
}
n2i() {   # slab $1 [x]; writes $D/n2i$1.rc
  geom $1
  X=; [ "${ROI:-1}" = 1 ] && X="--mask $D/k4_$1_n2i.npy --mz 0"
  if [ "${PIPE:-1}" = 1 ] && [ "$2" != x ]; then
    NWC_VRAM=${N2IVRAM:-9000M} sh $GR -g ${GPU:-recon} -c -e 3600 env N2I=$N2I IN=$P/f$1.zarr OUT=$D/n$1.zarr M=$m NC=$nc X="$X" sh $D/n2i.sh > $D/n2i$1.log 2>&1
  else sh $GR -g ${GPU:-recon} -e 3600 env N2I=$N2I IN=$P/f$1.zarr OUT=$D/n$1.zarr M=$m NC=$nc X="$X" sh $D/n2i.sh > $D/n2i$1.log 2>&1; fi
  echo $? > $D/n2i$1.rc
}
if [ "${PIPE:-1}" = 1 ]; then
  # FBP k+1 starts as soon as N2I k-1 ends (its decode warm-up overlaps slab k's case masks and N2I k's start-up), then runs alongside N2I k
  fbpw() {   # wait for FBP $1 (pid $fp); a shared failure runs again exclusively once N2I $pk is done
    wait $fp && return 0
    if [ -z "$FBPDRV" ] && grep -q "host memory refused" $D/fbp$1.log; then   # nvrm maps at most 32 GB of host memory (full-width scans)
      FBPDRV=libcuda; echo "e2e: FBP $1: nvrm refused the frame buffer's host map (> 32 GB), this and later FBP slabs on libcuda"
      fbp $1 && return 0
    fi
    echo "e2e: FBP $1 shared failed, again exclusively"; [ -n "$pp" ] && wait $pp; fbp $1 x || { echo "e2e: FBP $1 failed"; exit 1; }
  }
  pp=; pk=; kp=
  t0=$(date +%s); fbp $K0 & fp=$!; fbpw $K0; echo "e2e: slab $K0 FBP $(( $(date +%s) - t0 )) s (alone)"
  [ "${ROI:-1}" = 1 ] && { k4 $K0 & kp=$!; }
  for k in $(seq $K0 $K1); do
    [ -n "$kp" ] && { wait $kp || { echo "e2e: case masks of slab $k failed ($D/k4_$k.log)"; exit 1; }; }; kp=
    tp=$(date +%s); n2i $k & pp=$!; pk=$k
    tf=0; if [ $k -lt $K1 ]; then
      [ $k = $K0 ] && { tf0=$(date +%s); fbp $((k + 1)) & fp=$!; }
      fbpw $((k + 1)); tf=$(( $(date +%s) - tf0 ))
      [ "${ROI:-1}" = 1 ] && { k4 $((k + 1)) & kp=$!; }
    fi
    wait $pp; t2=$(date +%s)
    [ "$(cat $D/n2i$k.rc)" = 0 ] || { echo "e2e: N2I $k shared failed, again exclusively"; n2i $k x; [ "$(cat $D/n2i$k.rc)" = 0 ] || { echo "e2e: N2I $k failed"; exit 1; }; }
    if [ -e $D/stop ] && [ $k -lt $K1 ]; then   # both jobs are done here, so the GPU is free
      [ -n "$kp" ] && wait $kp; fin $k; wait; rm -f $D/stop; echo "e2e: STOPPED after slab $k; resume with K0 = $((k + 1)), K1 = $K1"; exit 75
    fi
    [ $((k + 2)) -le $K1 ] && { tf0=$(date +%s); fbp $((k + 2)) & fp=$!; }
    fin $k
    if [ $k -lt $K1 ]; then echo "e2e: slab $k: N2I $((t2 - tp)) s (with FBP $((k + 1)) alongside, $tf s); $(( $(date +%s) - T0 )) s so far"
    else echo "e2e: slab $k: N2I $((t2 - tp)) s (alone); $(( $(date +%s) - T0 )) s so far"; fi
  done
else
for k in $(seq $K0 $K1); do
  geom $k; t0=$(date +%s)
  fbp $k x || { echo "e2e: FBP $k failed"; exit 1; }
  t1=$(date +%s); [ "${ROI:-1}" = 1 ] && { k4 $k || { echo "e2e: case masks of slab $k failed"; exit 1; }; }
  n2i $k x; [ "$(cat $D/n2i$k.rc)" = 0 ] || { echo "e2e: N2I $k failed"; exit 1; }
  t2=$(date +%s); fin $k
  echo "e2e: slab $k (Z $s .. $ce): FBP $((t1 - t0)) s, N2I $((t2 - t1)) s; $(( $(date +%s) - T0 )) s so far"
done
fi
wait
echo "e2e: DONE slabs $K0..$K1 in $(( $(date +%s) - T0 )) s, $(du -sb $F | cut -f1) B"
# mask (A), case-only (the user's standing rule 2026-12-18): the case and everything outside it zeroed, all it encloses kept; the
# unmasked OUT stays. MASK=none skips it; MASKED= the masked volume's path.
if [ "${MASK:-A}" = A ]; then
  MO=${MASKED:-${F%.zarr}_A_q1.zarr}
  if [ "${ROI:-1}" = 1 ]; then   # the slabs' case masks onto F's planes (F plane = (slab z0 - ZLO) / 4 + slab plane)
    a=; for k in $(seq $K0 $K1); do geom $k; a="$a $D/k4_$k.npz $(( (z0 - ZLO) / 4 )) $(( (s - ZLO) / 4 )) $(( (ce - ZLO) / 4 ))"; done
    $RECON_PY -I $(dirname $0)/k4cat.py $D/k4_all.npz $(( (ZHI - ZLO) / 4 + 1 )) $a || { echo "e2e: k4cat failed"; exit 1; }
    export MASKA_K4=$D/k4_all.npz
  fi
  flock $RECON_SCRATCH/maska.lock nice -n 19 $RECON_PY -I $(dirname $0)/maska.py $F $MO ${MASKT:-112} ${MASKJ:-5} > $D/maska.log 2>&1 || { echo "e2e: maska failed"; exit 1; }
  echo "e2e: mask (A) -> $MO: $(tail -1 $D/maska.log)"
fi
