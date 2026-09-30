#!/usr/bin/env bash
# s5: after s4 exits -- 372r P/C smoke retry, then GDAKI context/residency diagnostic
cd /home/user/Code/Dissecting-IBGDA/Dissecting-IBGDA-Experiments
S=results/sec432_validation/20260914T102042Z
until grep -q "^### done" $S/smoke/s4/logs/run_smokepc.log; do sleep 15; done
echo "s4 done $(date -u +%T)"
JOBID=1559536 OUT=$S/smoke/s5 PASSES=1 TAG=smokepc STALL_S=90 RETRIES=5 LEG_TIMEOUT=900 LEGS="372r_lean_O3" \
  SEAM="--seam-grid 528 --seam-tpb 256 --seam-iters 3 --seam-warm-min 5 --seam-rounds 60000 --seam-pc 1 --seam-pc-nev 4" \
  Experiments/sec432/run_sec432.sh
D="--seam-grid 528 --seam-tpb 256 --seam-iters 5 --seam-warm-min 10 --seam-rounds 60000 --seam-callers c8 --seam-bytes 8 --seam-nev 0,4,16 --seam-states dormant,empty,active,wait"
for spec in "gin231_inst_O3 32" "gin231_inst_O3 528" "gin231_lean_O3 32" "gin231_lean_O3 528"; do
  set -- $spec
  JOBID=1559536 OUT=$S/smoke/s5 PASSES=1 TAG=gdiag SUFFIX=ctx$2 GIN_NCTX=$2 STALL_S=90 RETRIES=5 LEG_TIMEOUT=900 LEGS="$1" SEAM="$D" \
    Experiments/sec432/run_sec432.sh
done
echo "s5 done $(date -u +%T)"
