#!/usr/bin/env bash
# E8 -- WQE inlining vs pointer (gather) payload, mini-gda. Where does copying
# the payload into the WQE stop paying? Inline WQE spans ceil((36+N)/64)
# WQEBBs (1 up to 28 B, 2 to 92 B, 4 to 220 B); the pointer WQE is always one
# WQEBB plus a NIC DMA read of the payload.
# Cells per size x {inline,pointer}: lat (putc), issue, msgrate qps1 b16,
# msgrate qps16 b16. Sizes step across the WQEBB boundaries.
# Usage: JOBID=<id> NODES=... scripts/oneop/run_e8.sh
set -uo pipefail
HERE="$(cd "$(dirname "$0")/../.." && pwd)"
JOBID=${JOBID:-${SLURM_JOB_ID:-}}; NODES=${NODES:-}; DEV=${DEV:-mlx5_0}
STAMP=${STAMP:-$(date -u +%Y%m%dT%H%M%SZ)}
OUT="$HERE/results/e8_inline/$STAMP"; mkdir -p "$OUT"; RAW="$OUT/raw.log"
SRUN="srun ${JOBID:+--jobid=$JOBID} --mpi=pmix ${NODES:+-w $NODES} -N2 --ntasks-per-node=1 \
      --gpus-per-task=1 --overlap --export=ALL"
# 2026-09-11: INIT=<node> makes that node rank 0 (the initiator) regardless of
# srun's -w normalisation, via an arbitrary-distribution hostfile (see
# run_ladder.sh). Without INIT the lower-numbered node of the pair is rank 0.
if [[ -n "${INIT:-}" ]]; then
  _TGT=$(echo "${PAIR:-$NODES}" | tr ',' '\n' | grep -v "^$INIT$" | head -1)
  printf '%s\n%s\n' "$INIT" "$_TGT" > "$OUT/hostfile"; export SLURM_HOSTFILE="$OUT/hostfile"
  SRUN="srun ${JOBID:+--jobid=$JOBID} --mpi=pmix -m arbitrary -N2 -n2 --ntasks-per-node=1 --gpus-per-task=1 --overlap --export=ALL"
fi
MGDA=${MGDA:-$HERE/Experiments/mgda_bench_e8}
SIZES=${SIZES:-"8 16 28 32 64 92 128 220"}
LATCSV="$OUT/e8_lat.csv"; RATECSV="$OUT/e8_rate.csv"
echo "impl,host,mode,uar,fence,sqloc,inline,bytes,iter,dev_ns,wqe_ctr,spins,transport,dcts,submitters,db_order,poll_order,arm" > "$LATCSV"
echo "impl,host,mode,uar,fence,sqloc,inline,bytes,qps,posts,batch,elapsed_ns,mops,sm_mhz,transport,dcts,submitters,db_order,poll_order,arm,cfg" > "$RATECSV"

run() {  # run <csv> <arm> <tailcfg> <args...>
  # 2026-09-15 (BIG-RERUN): bounded attempt (E8_TO, default 300 s incl. a 20 s BENCH_BOOST_MS) and one retry
  # when an attempt appends no rows (srun/PMIx startup stall); was a single 900 s attempt.
  local csv=$1 arm=$2 cfg=$3; shift 3
  local a before
  for a in 1 2; do
    before=$(wc -l < "$csv")
    echo "### $arm $cfg attempt=$a | $*" >> "$RAW"
    ( timeout ${E8_TO:-300} $SRUN "$MGDA" --dev $DEV "$@" 2>>"$RAW" ) | grep ^minigda \
      | sed "s/\$/,$arm${cfg:+,$cfg}/" >> "$csv"
    [[ $(wc -l < "$csv") -gt $before ]] && return 0
    echo "### EMPTY attempt $a: $arm $cfg" >> "$RAW"; sleep 5
  done
  echo "### GAVE UP: $arm $cfg | $*" >> "$RAW"
}

for BY in $SIZES; do
  for ARM in on off; do
    A=$([[ $ARM == on ]] && echo inl || echo ptr)
    run "$LATCSV"  $A "" --mode lat   --bytes $BY --inline $ARM --iters 10000
    run "$LATCSV"  $A "" --mode issue --bytes $BY --inline $ARM --iters 10000
    run "$RATECSV" $A "qps1_b16"  --mode msgrate --bytes $BY --inline $ARM --posts 65536 --qps 1  --batch 16
    run "$RATECSV" $A "qps16_b16" --mode msgrate --bytes $BY --inline $ARM --posts 65536 --qps 16 --batch 16
  done
done
# pointer-only tail beyond the inline cap
for BY in 512 4096; do
  run "$RATECSV" ptr "qps16_b16" --mode msgrate --bytes $BY --inline off --posts 65536 --qps 16 --batch 16
  run "$LATCSV"  ptr "" --mode lat --bytes $BY --inline off --iters 10000
done
echo "===== E8 done -> $OUT" >&2
grep -h "VALIDATE" "$RAW" | grep -vc "mismatched=0" >&2 || true
