#!/usr/bin/env bash
# Chain C (2026-09-15/16): after the H3 paced leg exits -> H2 preflight (kolyoz59 -> kolyoz58, 3 reps) -> W1 warm-state
# control (kolyoz59 -> kolyoz58, 3 reps, 45 s idle before every cell). Both free kolyoz41, so analysis can run there again.
set -uo pipefail
E=$(cd "$(dirname "$0")/../../.." && pwd); cd "$E"
C=$E/results/validation/pib/20260915T203000Z-pibB; L=$C/chainC.log
log() { echo "== $* $(date -u +%FT%TZ)" >> "$L"; }
log "chain C start (waiting for run_h3.sh h3pace)"
while pgrep -f 'bash scripts/validation/pibB/run_h[3]\.sh' >/dev/null; do sleep 30; done
log "H3 finished"
( cd ~/h2bin && md5sum -c MD5SUMS --quiet ) >> "$L" 2>&1 || log "h2bin md5 check skipped/failed"
JOBID=1561452 INIT=kolyoz59 TGT=kolyoz58 REPS=3 OUT=$C/H2-handler scripts/validation/pibB/run_h2_preflight.sh \
  > $C/H2-handler/run_h2.log 2>&1
log "H2 preflight exited rc=$?"
( cd ~/w1bin && md5sum -c MD5SUMS --quiet ) >> "$L" 2>&1 || { log "w1bin md5 MISMATCH - stop"; exit 1; }
JOBID=1561452 PAIR=kolyoz58,kolyoz59 INIT=kolyoz59 REPS=3 LEGS=w1 OUT=$C/W1-warmstate STALL_S=90 STAMP=w1 \
  MGDA=$HOME/w1bin/mgda_bench_o5p2d MTAG=o5p2d SAMPLE_S=1 scripts/validation/pibB/run_w1.sh \
  > $C/W1-warmstate/run_w1.log 2>&1
log "W1 exited rc=$? cells=$(($(wc -l < $C/W1-warmstate/cells.csv) - 1))"
