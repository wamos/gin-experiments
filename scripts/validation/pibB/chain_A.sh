#!/usr/bin/env bash
# Chain A (2026-09-15): wait for the BIG-RERUN night chain to exit -> makeups -> SEC432 campaign
# (stages gctx(32,528) core queues kib7 pc) on kolyoz59 -> kolyoz58. Log: results/sec432_validation/20260914T102042Z/logs/chainA.log
set -uo pipefail
E=$(cd "$(dirname "$0")/../../.." && pwd); cd "$E"
S=results/sec432_validation/20260914T102042Z; L=$S/logs/chainA.log; mkdir -p $S/logs
log() { echo "== $* $(date -u +%FT%TZ)" >> "$L"; }
log "chain A start"
while pgrep -f 'bash \./run_bigrerun_nigh[t]' >/dev/null || pgrep -f 'bash \./run_rate_ct[a]s' >/dev/null; do sleep 30; done
log "night chain exited"
sleep 20
JOBID=1561452 scripts/validation/pibB/run_makeups_0915.sh >> "$L" 2>&1
log "makeups exited rc=$?"
( cd Experiments/sec432/bin && md5sum -c MD5SUMS --quiet ) >> "$L" 2>&1 || { log "sec432 binaries md5 MISMATCH - stop"; exit 1; }
JOBID=1561452 OUT=$S STAGES="gctx core queues kib7 pc" GCTX_LIST="32 528" INIT=kolyoz59 TGT=kolyoz58 SAMPLE_S=30 \
  Experiments/sec432/run_campaign_sec432.sh >> "$L" 2>&1
log "sec432 campaign exited rc=$?"
