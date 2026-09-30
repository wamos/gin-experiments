#!/usr/bin/env bash
# Ladder makeup for one GAVE UP mini-gda cell (srun stall), original rep tag.
# Usage: JOBID=<id> STAMP=<stamp> REP=<n> CELL=B1 CFG=packed_q8_b16 BUILD=o5p2 scripts/rate/run_ladder_makeup_mgda.sh -- <mgda args>
set -uo pipefail
HERE="$(cd "$(dirname "$0")/../.." && pwd)"
JOBID=${JOBID:?}; STAMP=${STAMP:?}; REP=${REP:?}; CELLN=${CELL:?}; CFG=${CFG:?}; BUILD=${BUILD:-o5p2}
[[ "${1:-}" == "--" ]] && shift
INIT=${INIT:-kolyoz59}; TGT=${TGT:-kolyoz58}; PAIRTAG="$INIT-$TGT"; NIC=${NIC:-mlx5_0}
OUT=$HERE/results/ladder/$STAMP; RAW="$OUT/raw.log"; TO=${TO:-150}
BIN=${BIN:-$HOME/ladderbin}; MGDA=$BIN/mgda_bench_$BUILD
export SLURM_HOSTFILE="$OUT/hostfile"
SRUN="srun --jobid=$JOBID --mpi=pmix -m arbitrary -N2 -n2 --ntasks-per-node=1 --gpus-per-task=1 --overlap --export=ALL"
MRATE="$OUT/minigda_rate.csv"; WIRE="$OUT/wire.csv"
CELL=$(( $(grep -c "^### cell=" "$RAW") + 1 ))
snap() { srun --jobid=$JOBID -w "$INIT,$TGT" -N2 --ntasks-per-node=1 --overlap --export=ALL \
    bash -c "echo \"\$(hostname) \$(cat /sys/class/infiniband/$NIC/ports/1/counters/port_xmit_packets) \$(cat /sys/class/infiniband/$NIC/ports/1/counters/port_rcv_packets)\"" \
    </dev/null 2>/dev/null | while read -r h x r; do echo "$CELL,$REP,$PAIRTAG,$CELLN,$CFG,$1,$h,$NIC,$x,$r" >> "$WIRE"; done; }
MBASE="--dev auto --mode msgrate --bytes 8 --inline on --uar-per-qp on"
echo "### cell=$CELL rep=$REP $CELLN/$CFG | MAKEUP $MGDA $MBASE $*" >> "$RAW"
snap pre
for a in 1 2 3; do
  before=$(wc -l < "$MRATE")
  ( timeout "$TO" $SRUN "$MGDA" $MBASE "$@" </dev/null 2>>"$RAW" ) | grep -E "^minigda" | sed "s/\$/,$REP,$PAIRTAG,$CELLN,$CFG/" >> "$MRATE"
  [[ $(wc -l < "$MRATE") -gt $before ]] && break
  echo "### EMPTY makeup attempt $a" >> "$RAW"; sleep 5
done
snap post
echo "===== makeup done $CELLN/$CFG rep=$REP" >&2
