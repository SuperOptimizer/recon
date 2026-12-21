#!/bin/sh
# one object of tools/ingest.sh: fetched into OUT/.ingest/tmp, converted (recon pbraw) or compressed (zstd) into the tree, checked, the raw
# copy deleted; one "ok" line in the log. usage: ingest1.sh KEY SIZE ETAG MODE [NOISE|FLAT]   (MODE zst, lossless, proj, noise)
# env: PREFIX OUT RECON STEP MINFREE_GB INGEST_TMP (set by ingest.sh), TMP_MINFREE_GB (300), CONV_SLOTS (unset: no limit; N: at most N conversions at once, 2 GB each)
k=$1; sz=$2; et=$3; mode=$4; arg=${5:-}
BUCKET=https://vesuvius-challenge-open-data.s3.us-east-1.amazonaws.com
I=$OUT/.ingest
rel=${k#$PREFIX/}; dst=$OUT/$rel
case $mode in zst) fin=$dst.zst;; *) fin=$dst.pbd;; esac
[ -s "$fin" ] && { [ $mode != noise ] || [ -s "$(dirname "$(dirname "$dst")")/noise.txt" ]; } && exit 0
while [ "$(df -Pk "$OUT" | awk 'NR == 2 {print int($4 / 1048576)}')" -lt "${MINFREE_GB:-150}" ]; do sleep 30; done
# the raw staging (INGEST_TMP) may share a disk with other work: wait while it has less than TMP_MINFREE_GB (300) free
T=${INGEST_TMP:-$OUT/.ingest/tmp}; mkdir -p "$T"
while [ "$(df -Pk "$T" | awk 'NR == 2 {print int($4 / 1048576)}')" -lt "${TMP_MINFREE_GB:-300}" ]; do sleep 30; done
mkdir -p "$(dirname "$dst")"
tmp=${INGEST_TMP:-$I/tmp}/$(echo "$rel" | tr / _)
t0=$(date +%s.%N)
ok=0
for t in 1 2 3; do
  if curl -s -f -o "$tmp" "$BUCKET/$k" && [ "$(stat -c %s "$tmp")" = "$sz" ]; then ok=1; break; fi
  sleep 10
done
[ $ok = 1 ] || { rm -f "$tmp"; echo "FAILED fetch $k" >> $I/log; exit 1; }
t1=$(date +%s.%N)
if [ -n "${CONV_SLOTS:-}" ]; then   # a free slot of CONV_SLOTS (locks, freed when this script ends, however it ends)
  got=; while [ -z "$got" ]; do
    for c in $(seq $CONV_SLOTS); do exec 9> "$T/.conv$c"; flock -n 9 && { got=1; break; }; done
    [ -n "$got" ] || sleep 1
  done
  t1=$(date +%s.%N)
fi
case $mode in
  zst) zstd -q -1 -f "$tmp" -o "$fin.part" && mv "$fin.part" "$fin" || ok=0;;
  noise) $RECON pbnoise --dark "$tmp" --flat "$arg" --out "$(dirname "$(dirname "$dst")")/noise.txt" > /dev/null &&
         $RECON pbraw --in "$tmp" --out "$fin" --lossless 1 --source "$k" --etag "$et" --size "$sz" > /dev/null || ok=0;;
  lossless) $RECON pbraw --in "$tmp" --out "$fin" --lossless 1 --source "$k" --etag "$et" --size "$sz" > /dev/null || ok=0;;
  proj) $RECON pbraw --in "$tmp" --out "$fin" --noise "$arg" --step "${STEP:-0.5}" --source "$k" --etag "$et" --size "$sz" > /dev/null || ok=0;;
esac
t2=$(date +%s.%N)
rm -f "$tmp"
[ $ok = 1 ] || { echo "FAILED convert $k" >> $I/log; exit 1; }
echo "ok $mode $sz $(stat -c %s "$fin") $(echo "$t0 $t1 $t2" | awk '{printf "%.1f %.1f", $2 - $1, $3 - $2}') $rel" >> $I/log
