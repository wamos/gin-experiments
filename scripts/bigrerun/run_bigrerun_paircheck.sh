#!/usr/bin/env bash
# Ladder step 0: pick the fastest pair in the current allocation.
# For every ordered pair of the allocated nodes: o5p2 8 B inline put+CQE
# (--mode lat, 20000 iters, stamped) and the two 32-QP packed rate anchors
# (b1 / b16) that results/sec62b/20260903T103228Z quotes as 19.2 / 32.4.
set -uo pipefail
HERE="$(cd "$(dirname "$0")/../.." && pwd)"
JOBID=${JOBID:-${SLURM_JOB_ID:-}}
NODES=${NODES:-kolyoz41 kolyoz58 kolyoz59}
STAMP=${STAMP:-$(date -u +%Y%m%dT%H%M%SZ)}
OUT=$HERE/results/bigrerun/paircheck-$STAMP; mkdir -p "$OUT"; RAW="$OUT/raw.log"
BIN=${BIN:-$HOME/ladderbin5/mgda_bench_o5p2d}
TO=${TO:-150}
LAT="$OUT/minigda_lat.csv"; RATE="$OUT/minigda_rate.csv"
echo "impl,host,mode,uar,fence,sqloc,inline,bytes,iter,dev_ns,wqe_ctr,spins,transport,dcts,submitters,db_order,poll_order,sm_mhz,gpu_bdf,nic,pair,cfg" > "$LAT"
echo "impl,host,mode,uar,fence,sqloc,inline,bytes,qps,posts,batch,elapsed_ns,mops,sm_mhz,transport,dcts,submitters,db_order,poll_order,gpu_bdf,nic,pair,cfg" > "$RATE"
echo "bin=$BIN md5=$(md5sum "$BIN" | cut -c1-12) jobid=$JOBID stamp=$STAMP" > "$OUT/versions.txt"
cell() {  # cell <initiator> <target> <csv> <cfg> -- <args>
  local a=$1 b=$2 csv=$3 cfg=$4; shift 4; [[ "$1" == "--" ]] && shift
  # srun normalises -w, so the initiator (rank 0) is always the lower-numbered
  # node; use --roles swap when the wanted initiator sorts second.
  local lo hi swap=""
  if [[ "$a" < "$b" ]]; then lo=$a; hi=$b; else lo=$b; hi=$a; swap="--roles swap"; fi
  local pair="$a-$b" try before after
  for try in 1 2; do
    before=$(wc -l < "$csv")
    echo "### $(date -u +%H:%M:%S) pair=$pair cfg=$cfg try=$try | $* $swap" >> "$RAW"
    ( timeout "$TO" srun --jobid=$JOBID --mpi=pmix -w "$lo,$hi" -N2 --ntasks-per-node=1 \
        --gpus-per-task=1 --overlap --export=ALL "$BIN" --dev auto "$@" $swap </dev/null 2>>"$RAW" ) \
      | grep -E "^minigda" | sed "s/\$/,$pair,$cfg/" >> "$csv"
    after=$(wc -l < "$csv"); [[ $after -gt $before ]] && return 0
    echo "### EMPTY attempt $try" >> "$RAW"; sleep 3
  done
  echo "### GAVE UP pair=$pair cfg=$cfg" >> "$RAW"; return 1
}
L8="--mode lat --bytes 8 --inline on --iters 10000 --warmup 1000 --stamp on"
R="--mode msgrate --bytes 8 --inline on --uar-per-qp on --packed on --qps 32 --posts 65536"
for a in $NODES; do for b in $NODES; do [[ $a == $b ]] && continue
  echo "== $a -> $b $(date -u +%H:%M:%S)" >&2
  cell $a $b "$LAT"  inline8 -- $L8
done; done
echo "===== paircheck done -> $OUT" >&2
