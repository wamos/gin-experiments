#!/usr/bin/env bash
# Chain B (2026-09-15): wait for chain A (makeups + SEC432) to exit -> H3 on the Figure-1 pair kolyoz41 (rank 0) <-> kolyoz59:
# leg h3 (3 reps), then h3pilot + h3delay (1 rep). The paced leg (h3pace) needs pace values chosen from the pilot: run by hand.
set -uo pipefail
E=$(cd "$(dirname "$0")/../../.." && pwd); cd "$E"
C=$E/results/validation/pib/20260915T203000Z-pibB; O=$C/H3-load; mkdir -p "$O"; L=$O/chainB.log
log() { echo "== $* $(date -u +%FT%TZ)" >> "$L"; }
log "chain B start"
while pgrep -f 'bash scripts/validation/pibB/chain_[A]' >/dev/null; do sleep 30; done
log "chain A exited"
( cd ~/h3bin && md5sum -c MD5SUMS --quiet ) >> "$L" 2>&1 || { log "h3bin md5 MISMATCH - stop"; exit 1; }
JOBID=1561452 PAIR=kolyoz41,kolyoz59 REPS=3 LEGS=h3 OUT=$O STALL_S=90 STAMP=h3 scripts/validation/pibB/run_h3.sh > $O/run_h3.log 2>&1
log "h3 exited rc=$? cells=$(($(wc -l < $O/cells.csv) - 1))"
last=$(tail -1 $O/cells.csv | cut -d, -f1)
JOBID=1561452 PAIR=kolyoz41,kolyoz59 REPS=1 LEGS="h3pilot h3delay" OUT=$O STALL_S=90 STAMP=h3 CELL0=$last PROV_SFX=_pilot \
  scripts/validation/pibB/run_h3.sh > $O/run_h3pilot.log 2>&1
log "h3pilot+h3delay exited rc=$? cells=$(($(wc -l < $O/cells.csv) - 1))"
