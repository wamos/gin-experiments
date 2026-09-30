#!/usr/bin/env bash
# Follow-up to run_regseam.sh (2026-09-13, after pass 2):
#   A) streaming caller: the seam inside a memory-bound triad (WORK=1),
#      all five arms, warp seam, synchronized schedule.
#   B) library queue geometry: NVSHMEM at 64 and 528 RC QPs per PE (528 = one
#      per CTA, mini-gda's geometry), GDAKI at 128 and 528 contexts; compute
#      caller, warp seam, 8 B.
#   JOBID=<id> OUT=<r2_seam dir> scripts/kernelcost/run_regseam_followup.sh
set -uo pipefail
HERE="$(cd "$(dirname "$0")/../.." && pwd)"
JOBID=${JOBID:?}
OUT=${OUT:?}
COMMON="--seam-grid 528 --seam-tpb 256 --seam-iters 20 --seam-variants 0,1,2,3 --seam-stagger 0 --seam-warpseam 1"
echo "== A) streaming caller $(date -u +%T)" >&2
SUFFIX=_stream SEAM="$COMMON --seam-work 1 --seam-stream-passes 2 --seam-nlive 16,48 --seam-bytes 8,7168 --seam-nev 0,4,16" \
  JOBID=$JOBID OUT=$OUT/stream REPEATS=3 "$HERE/scripts/kernelcost/run_regseam.sh"
echo "== B) queue geometry $(date -u +%T)" >&2
QSEAM="$COMMON --seam-work 0 --seam-rounds 60000 --seam-nlive 16,48 --seam-bytes 8 --seam-nev 0,4,16"
for rc in 64 528; do
  SUFFIX=_rc$rc RC_PER_PE=$rc SEAM="$QSEAM" LEGS="372r 372i" JOBID=$JOBID OUT=$OUT/queues REPEATS=3 "$HERE/scripts/kernelcost/run_regseam.sh"
done
for ctx in 128 528; do
  SUFFIX=_ctx$ctx GIN_NCTX=$ctx SEAM="$QSEAM" LEGS="gin231" JOBID=$JOBID OUT=$OUT/queues REPEATS=3 "$HERE/scripts/kernelcost/run_regseam.sh"
done
echo "== done $(date -u +%T)" >&2
