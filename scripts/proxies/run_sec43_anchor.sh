#!/usr/bin/env bash
# sec43: short mini-gda anchor on the current allocation before
# selecting the pair. Same binaries (md5) and flags as run_sec62.sh's
# anchors/placement legs; o5p2 + o2p1, 8 B inline put+CQE and rtt, both
# directions (--roles swap), REPS repeats. Compared against the per-node
# matrix of the 2026-09-02 sec62 runs (results/sec62/).
set -uo pipefail
HERE="$(cd "$(dirname "$0")/../.." && pwd)"
JOBID=${JOBID:-${SLURM_JOB_ID:-}}
PAIR=${PAIR:-kolyoz41,kolyoz59}
REPS=${REPS:-1}
ITERS=${ITERS:-20000}; WARMUP=${WARMUP:-1000}; RTT_ITERS=${RTT_ITERS:-5000}
STAMP=${STAMP:-$(date -u +%Y%m%dT%H%M%SZ)}
OUT=${OUT:-$HERE/results/sec43/$STAMP/anchor}; mkdir -p "$OUT"
RAW="$OUT/raw.log"
N1=${PAIR%%,*}; N2=${PAIR##*,}; PAIRTAG=${PAIR//,/-}
SRUN="srun ${JOBID:+--jobid=$JOBID} --mpi=pmix -w $PAIR -N2 --ntasks-per-node=1 \
      --gpus-per-task=1 --overlap --export=ALL"
MGDA=$HERE/Experiments/mgda_bench
MLAT="$OUT/minigda_lat.csv"
MHDR="impl,host,mode,uar,fence,sqloc,inline,bytes,iter,dev_ns,wqe_ctr,spins,\
transport,dcts,submitters,db_order,poll_order,sm_mhz,gpu_bdf,nic"
[[ -s "$MLAT" ]] || echo "$MHDR,rep,pair,cell,cfg" > "$MLAT"
TO=${TO:-120}
CELL=0
run_retry() {  # run_retry <suffix> -- <cmd...>
  local sfx=$1; shift; [[ "$1" == "--" ]] && shift
  local before after a
  for a in 1 2; do
    before=$(wc -l < "$MLAT")
    ( timeout "$TO" $SRUN "$@" </dev/null 2>>"$RAW" ) \
      | grep -E "^minigda" | sed "s/\$/$sfx/" >> "$MLAT"
    after=$(wc -l < "$MLAT")
    [[ "$after" -gt "$before" ]] && return 0
    echo "### EMPTY attempt $a (timeout ${TO}s), retrying: $*" >> "$RAW"
    sleep 5
  done
  echo "### GAVE UP after 2 attempts: $*" >> "$RAW"
  return 1
}
mgda() {  # mgda <rep> <cell> <cfg> <bin> -- <args>
  local rep=$1 name=$2 cfg=$3 bin=$4; shift 4; [[ "$1" == "--" ]] && shift
  CELL=$((CELL + 1))
  echo "### cell=$CELL rep=$rep minigda/$name/$cfg | ${MGDA}_$bin $* --dev auto" >> "$RAW"
  run_retry ",$rep,$PAIRTAG,$name,$cfg" -- "${MGDA}_$bin" --dev auto "$@"
}
{
  echo "stamp=$STAMP pair=$PAIR jobid=$JOBID reps=$REPS iters=$ITERS warmup=$WARMUP rtt_iters=$RTT_ITERS"
  for b in o5p2 o2p1; do echo "mgda_bench_$b: $(md5sum "${MGDA}_$b" | cut -c1-12)"; done
} > "$OUT/versions.txt"
L8="--bytes 8 --inline on --iters $ITERS --warmup $WARMUP --stamp on"
for r in $(seq 1 "$REPS"); do
  for c in o5p2 o2p1; do
    echo "== rep$r $c $(date -u +%H:%M:%S)" >&2
    mgda "$r" "$c" inline8      "$c" -- --mode lat $L8
    mgda "$r" "$c" swap_inline8 "$c" -- --mode lat $L8 --roles swap
    mgda "$r" "$c" rtt          "$c" -- --mode rtt --iters $RTT_ITERS --warmup $WARMUP
    mgda "$r" "$c" swap_rtt     "$c" -- --mode rtt --iters $RTT_ITERS --warmup $WARMUP --roles swap
  done
done
echo "done $(date -u +%H:%M:%S)" >&2
