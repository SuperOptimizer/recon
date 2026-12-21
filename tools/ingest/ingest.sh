#!/bin/sh
# A scan's projections from the public open-data bucket (anonymous S3 GETs, no credentials) into a local recon tree, fetch, convert
# and delete overlapped: W workers (ingest1.sh) each take the next file, fetch it, convert it (recon pbraw: projections at 0.5 sigma of
# the part's noise model, darks and flats lossless, all pband), check it and delete the raw copy; masters and other metadata files are
# kept as zstd (X.h5.zst, which acq reads). At most W raw files (0.6 GB each) exist at a time; a rerun skips what is done; workers wait
# while OUT's file system has less than MINFREE_GB free. Run it beside vol / n2i of the previous scan (CPU and network only, no GPU).
# usage: ingest.sh PREFIX OUT [W]     PREFIX: the scan's bucket prefix, e.g. PHerc0306B/projections/20250510062844; OUT: the tree root
#        env: RECON (recon binary), STEP (0.5), MINFREE_GB (150), INGEST_TMP (OUT/.ingest/tmp: the raw files; local disk when OUT is a network share), ORDER=last (the last scan files first, the parts side by side: the lowest slices can be reconstructed while the rest is fetched), FILTER (an extended regex: only matching frame files, for tests)
# Output: OUT/<part>/<acquisition>/... (vol --scroll OUT), OUT/<part>/<acquisition>/noise.txt, OUT/.ingest/{keys.tsv,log,summary}.
set -u
PREFIX=${1%/}; OUT=${2%/}; W=${3:-12}
export PREFIX OUT RECON=${RECON:-recon} STEP=${STEP:-0.5} MINFREE_GB=${MINFREE_GB:-150}
BUCKET=https://vesuvius-challenge-open-data.s3.us-east-1.amazonaws.com
HERE=$(cd "$(dirname "$0")" && pwd)
I=$OUT/.ingest; export INGEST_TMP=${INGEST_TMP:-$I/tmp}
mkdir -p $I $INGEST_TMP || exit 1
[ -s $I/keys.tsv ] || python3 -I $HERE/s3list.py "$PREFIX/" $I/keys.tsv || exit 1
if [ -n "${FILTER:-}" ]; then   # (a part of the scan: the keys matching this extended regex, plus every non-frame file and the first dark / flat files)
  grep -E "$FILTER|/det[0-9]_0000\.h5	|^[^	]*/[^/]*_0001\.h5	" $I/keys.tsv > $I/keys.sel || exit 1
  grep -Ev '/det[0-9]_' $I/keys.tsv >> $I/keys.sel; sort -u $I/keys.sel -o $I/keys.sel; K=$I/keys.sel
else K=$I/keys.tsv; fi
T0=$(date +%s)
# metadata first (masters: the scans' kinds and geometry come from them)
grep -Ev '/det[0-9]_' $K | while IFS='	' read k sz et; do sh $HERE/ingest1.sh "$k" "$sz" "$et" zst || exit 1; done || exit 1
$RECON info --scroll $OUT > $I/info.txt 2>&1 || { echo "ingest: recon info failed, see $I/info.txt"; exit 1; }
: > $I/jobs
for part in $(ls $OUT); do
  acq=$(ls $OUT/$part | grep '_0001$' | head -1)
  [ -n "$acq" ] || continue
  kinds=$(awk -v p="$part" '$1 == p":" {on = 1; next} /^[A-Za-z0-9]+:/ {on = 0} on && $1 == "scan" {sub(":", "", $2); sub(",", "", $3); print $2, $3}' $I/info.txt)
  dark=$(echo "$kinds" | awk '$2 == "dark" {print $1; exit}'); flat=$(echo "$kinds" | awk '$2 == "flat" {print $1; exit}')
  nz=$OUT/$part/$acq/noise.txt
  if [ ! -s $nz ]; then   # the part's noise model from its first dark and flat files (the flat fetched raw for it, then dropped)
    fk=$(grep "/$part/$acq/scan$(printf %04d $flat)/det[0-9]_0000.h5	" $I/keys.tsv | cut -f1)
    dk=$(grep "/$part/$acq/scan$(printf %04d $dark)/det[0-9]_0000.h5	" $I/keys.tsv)
    ftmp=$INGEST_TMP/noiseflat_$part.h5
    curl -s -f -o $ftmp "$BUCKET/$fk" || exit 1
    sh $HERE/ingest1.sh "$(echo "$dk" | cut -f1)" "$(echo "$dk" | cut -f2)" "$(echo "$dk" | cut -f3)" noise $ftmp || exit 1
    rm -f $ftmp
  fi
  grep "/$part/$acq/scan[0-9]*/det[0-9]_" $K | while IFS='	' read k sz et; do
    s=$(echo "$k" | sed 's|.*/scan0*\([0-9]*\)/det[0-9]_.*|\1|')
    kind=$(echo "$kinds" | awk -v s=$s '$1 == s {print $2}')
    case $kind in dark|flat) m=lossless;; proj) m=proj;; *) continue;; esac
    printf '%s %s %s %s %s\n' "$k" "$sz" "$et" "$m" "$nz" >> $I/jobs
  done
done
[ "${ORDER:-}" = last ] && awk '{match($1, /scan[0-9]+\/det[0-9]_[0-9]+/); print substr($1, RSTART, RLENGTH) "\t" $0}' $I/jobs | sort -r | cut -f2- > $I/jobs.r && mv $I/jobs.r $I/jobs
xargs -P $W -L 1 sh $HERE/ingest1.sh < $I/jobs
T1=$(date +%s)
awk -v w=$((T1 - T0)) '$1 == "ok" {n++; a += $3; b += $4; f += $5; c += $6} END {if (n) printf "ingest: %d files, %.1f GB fetched -> %.1f GB stored (%.1f %%) in %d s: %.0f MB/s fetched; per file %.1f s fetching, %.1f s converting\n", n, a / 1e9, b / 1e9, 100 * b / a, w, a / 1e6 / w, f / n, c / n}' $I/log | tee $I/summary
n=$(grep -c FAILED $I/log); [ "$n" = 0 ] || { echo "ingest: $n FAILED lines in $I/log (rerun to retry)"; exit 1; }
