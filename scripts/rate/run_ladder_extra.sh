#!/usr/bin/env bash
# Ladder add-on, run AFTER run_ladder.sh on the same stamp (same pair; never
# concurrently). Block B5: 64 QPs, one thread per QP, spread over 1..64 CTAs
# using the packed kernel's new --ctas (binary mgda_bench_o5p2_v2). Appends to the
# stamp's CSVs; the cell counter continues from raw.log.
# Usage: JOBID=<id> STAMP=<stamp> REPS=3 scripts/rate/run_ladder_extra.sh
set -uo pipefail
HERE="$(cd "$(dirname "$0")/../.." && pwd)"
JOBID=${JOBID:-${SLURM_JOB_ID:-}}; REPS=${REPS:-3}; STAMP=${STAMP:?}
INIT=${INIT:-kolyoz59}; TGT=${TGT:-kolyoz58}; PAIRTAG="$INIT-$TGT"; NIC=${NIC:-mlx5_0}
OUT=$HERE/results/ladder/$STAMP; RAW="$OUT/raw.log"; TO=${TO:-150}
BIN=${BIN:-$HOME/ladderbin}; MAIN=${MAIN:-o5p2d}; MGDA=$BIN/mgda_bench_$MAIN   # 2026-09-11: --ctas and the 256-QP cap are in every build now
export SLURM_HOSTFILE="$OUT/hostfile"
SRUN="srun ${JOBID:+--jobid=$JOBID} --mpi=pmix -m arbitrary -N2 -n2 --ntasks-per-node=1 \
      --gpus-per-task=1 --overlap --export=ALL"
MRATE="$OUT/minigda_rate.csv"; WIRE="$OUT/wire.csv"
CELL=$(grep -c "^### cell=" "$RAW")
snap() { local when=$1 rep=$2 cell=$3 cfg=$4
  srun ${JOBID:+--jobid=$JOBID} -w "$INIT,$TGT" -N2 --ntasks-per-node=1 --overlap --export=ALL \
    bash -c "echo \"\$(hostname) \$(cat /sys/class/infiniband/$NIC/ports/1/counters/port_xmit_packets) \$(cat /sys/class/infiniband/$NIC/ports/1/counters/port_rcv_packets)\"" \
    </dev/null 2>/dev/null | while read -r h x r; do echo "$CELL,$rep,$PAIRTAG,$cell,$cfg,$when,$h,$NIC,$x,$r" >> "$WIRE"; done; }
run_retry() { local ocsv=$1 re=$2 sfx=$3; shift 3; [[ "$1" == "--" ]] && shift; local before after a
  for a in 1 2; do before=$(wc -l < "$ocsv")
    ( timeout "$TO" $SRUN "$@" </dev/null 2>>"$RAW" ) | grep -E "$re" | sed "s/\$/$sfx/" >> "$ocsv"
    after=$(wc -l < "$ocsv"); [[ "$after" -gt "$before" ]] && return 0
    echo "### EMPTY attempt $a (timeout ${TO}s), retrying: $*" >> "$RAW"; sleep 5; done
  echo "### GAVE UP after 2 attempts: $*" >> "$RAW"; return 1; }
MBASE="--dev auto --mode msgrate --bytes 8 --inline on --uar-per-qp on --stamp on"
mg() { local rep=$1 cell=$2 cfg=$3; shift 3; [[ "$1" == "--" ]] && shift
  CELL=$((CELL + 1)); echo "### cell=$CELL rep=$rep $cell/$cfg | $MGDA $MBASE $*" >> "$RAW"
  snap pre "$rep" "$cell" "$cfg"; run_retry "$MRATE" "^minigda" ",$rep,$PAIRTAG,$cell,$cfg" -- "$MGDA" $MBASE "$@"; snap post "$rep" "$cell" "$cfg"; }
echo "extra: mgda_bench_$MAIN: $(md5sum "$MGDA" | cut -c1-32) (packed --ctas), $(date -u +%FT%TZ)" >> "$OUT/versions.txt"
# Also (extends blocks C1/C2 of run_ladder.sh, one thread per QP):
#   B6  64/128/256 QPs on ONE SM (2/4/8 warps of one CTA), 1 and 16 WQEs/db
#   C5  1/2/4/8 CTAs of 32 QPs (32..256 QPs), 1 and 16 WQEs/db -- where the
#       one-thread-per-QP path stops against the ceiling
# These need the QP cap raised from 64 to 256 (mgda_bench_o5p2_v2 only).
for r in $(seq 1 "$REPS"); do
  echo "== extra rep $r  B5 $(date -u +%H:%M:%S)" >&2
  for C in 1 2 4 8 16 32 64; do for B in 1 16; do
    mg "$r" B5 "packed_q64_c${C}_b$B" -- --packed on --ctas $C --qps 64 --batch $B --posts 65536
  done; done
  echo "== extra rep $r  B6 $(date -u +%H:%M:%S)" >&2
  for Q in 128 256; do for B in 1 16; do
    mg "$r" B6 "packed_q${Q}_c1_b$B" -- --packed on --ctas 1 --qps $Q --batch $B --posts 65536
  done; done
  echo "== extra rep $r  P $(date -u +%H:%M:%S)" >&2
  # P: target-address pattern control (added 2026-09-11): the same
  # cells with --stamp off write all WQEs of a QP into 64 shared 8 B slots
  # (512 B); stamped cells spread them over 4096 slots per QP. The 64-slot
  # pattern is what held the coalesced path at 222 M vs 260 with stamps.
  mg "$r" P "warp_q16_s256_b32_stampoff" -- --coalesce on --qps 16 --submitters 256 --batch 32 --posts $((16384*256)) --stamp off
  mg "$r" P "warp_q64_s256_b32_stampoff" -- --coalesce on --qps 64 --submitters 256 --batch 32 --posts $((16384*256)) --stamp off
  mg "$r" P "warp_q8_s256_b32_stampoff"  -- --coalesce on --qps 8 --submitters 256 --batch 32 --posts $((16384*256)) --stamp off
  mg "$r" P "cta_q64_b16_stampoff"       -- --qps 64 --batch 16 --posts 65536 --stamp off
  mg "$r" P "packed_q32_b16_stampoff"    -- --packed on --qps 32 --batch 16 --posts 65536 --stamp off
  mg "$r" P "warp_q1_s256_b32_stampoff"  -- --coalesce on --qps 1 --submitters 256 --batch 32 --posts $((16384*256)) --stamp off
  echo "== extra rep $r  C5 $(date -u +%H:%M:%S)" >&2
  for N in 1 2 4 8; do for B in 1 16; do
    mg "$r" C5 "packed_q$((32*N))_c${N}_b$B" -- --packed on --ctas $N --qps $((32*N)) --batch $B --posts 65536
  done; done
done
echo "===== extra done -> $OUT" >&2
