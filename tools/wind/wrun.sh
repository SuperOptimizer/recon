#!/bin/sh
# wrun.sh NAME SLOT...: the winding surface model's dense heads (nwc examples/winding volume, bf16) on recon boxes (mkzarr.py slots);
# per-cube f32 heads in NAME.dump for wmetric.py. Environment: WINDING_BIN (nwc's build/examples/winding), WINDING_CKPT (the
# scrollprize/winding_surface_model checkpoint), NWC_MCC, NWC_CACHE, CUDA_VISIBLE_DEVICES, GPU_LOCK (an flock file the run takes
# between cubes; it lets waiting users in), U8_LO / U8_HI (the u8 window, 1/cm; default the published-equivalent PHerc0306B one).
n=$1; shift
D=$(dirname "$0")
python3 -I $D/mkzarr.py $n.in.zarr $n.out.zarr ${U8_LO:--0.041566} ${U8_HI:-0.23765} "$@" || exit 1
env NWC_GEMM=bf16 NWC_ACT=bf16 NWC_TUNE=0 NWC_SEARCH=0 $WINDING_BIN volume $WINDING_CKPT --zarr $n.in.zarr --out $n.out.zarr --dump $n.dump \
  --um 8.64 ${GPU_LOCK:+--lock $GPU_LOCK --hold 1800} > $n.wlog 2>&1
echo "$n rc $? $(tail -1 $n.wlog)"
