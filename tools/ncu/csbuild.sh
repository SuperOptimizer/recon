#!/bin/sh
# tools/ncu/csbuild.sh MCCDIR MICROC OUT: recon built against glibc, dynamically, for NVIDIA's tools that inject through
# LD_PRELOAD or libcuda's CUDA_INJECTION64_PATH (Nsight Compute, compute-sanitizer): a static program cannot load them (ncu: "No
# kernels were profiled"). A tool, not part of the build: recon itself stays static, built by mcc alone. (After nwc's
# scripts/csbuild.sh.)
#   MCCDIR  an mcc install (mcc, cuda/, linux-x64/, VERSION); MICROC  a microc checkout at the same revision (its glibc headers,
#   mkcuda.sh); OUT  the build directory: OUT/cs-hw (mcudahw on glibc), OUT/recon. Needs the system's libcurl, libzstd, libblosc, libz.
set -e
MD=$1 M=$1/mcc U=$2 O=$3
G=$U/libc/glibc/include
[ -x "$M" ] && [ -d "$G" ] && [ -n "$O" ] || { echo "usage: csbuild.sh MCCDIR MICROC OUT" >&2; exit 2; }
R=$(cd "$(dirname "$0")/../.." && pwd)
mkdir -p "$O"
O=$(cd "$O" && pwd)
cd "$U"
sed 's|sh cuda/hw/mklib.sh "\$CC"|sh cuda/hw/mklib.sh "$MCC"|' mkcuda.sh > "$O/mkcuda-glibc.sh"   # (the device library: plain mcc)
HWCC="$M -mglibc -isystem $G" sh "$O/mkcuda-glibc.sh" "$M" "$O/cs-hw" hw
H=$O/cs-hw/cudahw
cat > "$O/glibcshim.c" <<'EOM'
#define _GNU_SOURCE
#include <errno.h>
#include <sched.h>
const char *mcuda_backend(void) { return "gpu"; }   /* (the mux's; libcudart here is mcudahw alone) */
long __clone_raw(int (*fn)(void *), void *stack, long flags, void *arg, int *ptid, void *fs, int *ctid)
{ (void)fs; long r = clone(fn, stack, (int)flags, arg, ptid, (void *)0, ctid); return r < 0 ? -errno : r; }
EOM
"$M" -mglibc -isystem "$G" -O2 -c "$O/glibcshim.c" -o "$O/glibcshim.o"
cd "$R"
# the Makefile's CUDA check wants <mcc dir>/cuda: CUDA points at the glibc mcudahw instead; LIBC empty: dynamic
nice -n 19 make -j16 B="$O" MCC="$M -mglibc -isystem $G" CUDA="$H" LIBC= \
    LIBS="$O/glibcshim.o -L$H/lib64 -lcudart -lcurl -lzstd -lblosc -lz -lm -lpthread -ldl" "$O/recon"
echo "csbuild: $O/recon"
