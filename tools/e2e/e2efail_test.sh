#!/bin/sh
# e2efail_test.sh: e2efail.re (the e2e log's real failure lines, for watchers such as finscan / armlate) matches each failure e2e.sh
# and runscan print and none of the retried ones (12-19: finscan's "e2e: .*failed" took "e2e: N2I 0 shared failed, again exclusively"
# for a failure and gave up on 0306B). Run: sh tools/e2e/e2efail_test.sh
RE=$(cat "$(dirname "$0")/e2efail.re"); bad=0
while IFS='|' read -r want line; do
  if printf '%s\n' "$line" | grep -Eq "$RE"; then got=1; else got=0; fi
  [ "$got" = "$want" ] || { echo "e2efail: FAIL ($want expected): $line"; bad=1; }
done <<'T'
0|e2e: N2I 0 shared failed, again exclusively
0|e2e: FBP 3 shared failed, again exclusively
0|e2e: FBP 4: nvrm refused the frame buffer's host map (> 32 GB), this and later FBP slabs on libcuda
0|e2e: slab 2: N2I 1626 s (with FBP 3 alongside, 1053 s); 9491 s so far
0|e2e: DONE slabs 0..13
1|e2e: N2I 0 failed
1|e2e: FBP 12 failed
1|e2e: case masks of slab 5 failed (/tmp/e2e/k4_5.log)
1|e2e: k4cat failed
1|e2e: maska failed
1|RUNSCAN PHerc1756p FAILED
T
[ $bad = 0 ] && echo "e2efail: ok"; exit $bad
