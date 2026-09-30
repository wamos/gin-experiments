#!/usr/bin/env bash
# run_rate_ctas.sh -- three wire-bracketed repeats of the library rate points
# of the rate-vs-CTAs figure, plus the optional GDAKI placement cell (16
# contexts shared GPU-wide by 1..16 CTAs, --ctxmap thread). The mini-gda
# series of that figure are the ladder cells (results/ladder/20260910T225741Z:
# cta_q*_b1, packed_q*_b16, cta_q16_b16). Cell commands are those of the
# earlier single-repeat runs; the pair, the initiator (INIT hostfile, as in
# run_ladder.sh) and the repeat count are new.
#
# Usage: JOBID=<id> PAIR=kolyoz58,kolyoz59 INIT=kolyoz59 REPS=3 scripts/rate/run_rate_ctas.sh
set -uo pipefail
HERE="$(cd "$(dirname "$0")/../.." && pwd)"
JOBID=${JOBID:-${SLURM_JOB_ID:-}}
PAIR=${PAIR:-kolyoz58,kolyoz59}
INIT=${INIT:-}
REPS=${REPS:-3}
NIC=${NIC:-mlx5_0}
STAMP=${STAMP:-$(date -u +%Y%m%dT%H%M%SZ)}
OUT=${OUT:-$HERE/results/rate_ctas/$STAMP}; mkdir -p "$OUT"; RAW="$OUT/raw.log"
ONLY=${ONLY:-}          # regex on "stack/cfg" to run a subset
BIN=${BIN:-$HOME/sec43bin}
NV=${NV:-$BIN/ibgda_bench_372s}
GIN=${GIN:-$BIN/gin_bench_231s}
GINT=${GINT:-$BIN/gin_bench_231t}     # + --ctxmap thread (2026-09-11)
PAIRTAG=${PAIR//,/-}

SRUN="srun ${JOBID:+--jobid=$JOBID} --mpi=pmix -w $PAIR -N2 --ntasks-per-node=1 \
      --gpus-per-task=1 --overlap --export=ALL"
if [[ -n "$INIT" ]]; then
  _TGT=$(echo "$PAIR" | tr ',' '\n' | grep -v "^$INIT$" | head -1)
  printf '%s\n%s\n' "$INIT" "$_TGT" > "$OUT/hostfile"; export SLURM_HOSTFILE="$OUT/hostfile"
  SRUN="srun ${JOBID:+--jobid=$JOBID} --mpi=pmix -m arbitrary -N2 -n2 --ntasks-per-node=1 --gpus-per-task=1 --overlap --export=ALL"
fi

HDR="mode,host,transport,bytes,ctas,threads,iters,msgs,ms,mmps,gbps,p50_ns,p99_ns,pe,\
sm_mhz,min_ns,p10_ns,p90_ns,p999_ns,max_ns,mean_ns,p50_first_ns,bg_ctas,bg_mmps"
CSV="$OUT/lib_rate.csv"; [[ -s "$CSV" ]] || echo "$HDR,rep,pair,stack,cfg" > "$CSV"
WIRE="$OUT/wire.csv"; [[ -s "$WIRE" ]] || echo "cell,rep,pair,stack,cfg,when,host,ibdev,xmit_pkts,rcv_pkts" > "$WIRE"
CELL=${CELL0:-0}
TO=${TO:-300}

snap() {  # snap <when> <rep> <stack> <cfg>
  local when=$1 rep=$2 stack=$3 cfg=$4
  srun ${JOBID:+--jobid=$JOBID} -w "$PAIR" -N2 --ntasks-per-node=1 --overlap --export=ALL \
    bash -c "echo \"\$(hostname) \$(cat /sys/class/infiniband/$NIC/ports/1/counters/port_xmit_packets) \$(cat /sys/class/infiniband/$NIC/ports/1/counters/port_rcv_packets)\"" \
    </dev/null 2>/dev/null | while read -r h x r; do
      echo "$CELL,$rep,$PAIRTAG,$stack,$cfg,$when,$h,$NIC,$x,$r" >> "$WIRE"
    done
}
run_retry() {  # run_retry <grep-re> <suffix> -- <cmd...>
  local re=$1 sfx=$2; shift 2; [[ "$1" == "--" ]] && shift
  local before after a
  for a in 1 2; do
    before=$(wc -l < "$CSV")
    ( timeout "$TO" $SRUN "$@" </dev/null 2>>"$RAW" ) | grep -E "$re" | sed "s/\$/$sfx/" >> "$CSV"
    after=$(wc -l < "$CSV")
    [[ "$after" -gt "$before" ]] && return 0
    echo "### EMPTY attempt $a (timeout ${TO}s), retrying: $*" >> "$RAW"; sleep 5
  done
  echo "### GAVE UP after 2 attempts: $*" >> "$RAW"; return 1
}
# bench <rep> <envfile|-> <stack> <cfg> <env...> -- <bin> <args...>
bench() {
  local rep=$1 envf=$2 stack=$3 cfg=$4; shift 4
  local envs=(); while [[ "$1" != "--" ]]; do envs+=("$1"); shift; done; shift
  [[ -n "$ONLY" && ! "$stack/$cfg" =~ $ONLY ]] && return 0
  CELL=$((CELL + 1))
  echo "### cell=$CELL rep=$rep $stack/$cfg ${envs[*]} | $*" >> "$RAW"
  snap pre "$rep" "$stack" "$cfg"
  ( [[ "$envf" != - ]] && source "$HERE/$envf"
    for e in "${envs[@]}"; do export "$e"; done
    run_retry "^(gin_|msgrate)" ",$rep,$PAIRTAG,$stack,$cfg" -- "$@" )
  snap post "$rep" "$stack" "$cfg"
}

{
  echo "stamp=$STAMP pair=$PAIR init=$INIT jobid=$JOBID reps=$REPS nic=$NIC"
  for b in "$NV" "$GIN" "$GINT"; do echo "$(basename "$b"): $(md5sum "$b" 2>/dev/null | cut -c1-12)"; done
} > "$OUT/versions.txt"

one_rep() {
  local r=$1 C NT D N T
  echo "== rep$r NVSHMEM 3.7.2 IBGDA rc=C, C CTAs x 256 $(date -u +%H:%M:%S)" >&2
  for C in 1 2 4 8 16 32 64; do
    bench "$r" env/nvshmem372_env.sh ibgda372 "rc${C}_c${C}_t256" NVSHMEM_HCA_LIST=$NIC:1 NVSHMEM_IBGDA_NUM_RC_PER_PE=$C NVSHMEM_IB_ENABLE_IBGDA=1 -- \
      "$NV" --mode msgrate --bytes 8 --iters 1000 --ctas $C --threads 256
  done
  echo "== rep$r IBRC $(date -u +%H:%M:%S)" >&2
  for C in 1 4 16 64; do
    bench "$r" env/nvshmem372_env.sh ibrc "c${C}_t256" NVSHMEM_HCA_LIST=$NIC:1 NVSHMEM_REMOTE_TRANSPORT=ibrc NVSHMEM_IB_ENABLE_IBGDA=0 -- \
      "$NV" --mode msgrate --bytes 8 --iters 1000 --ctas $C --threads 256
  done
  echo "== rep$r GIN proxy $(date -u +%H:%M:%S)" >&2
  for NT in 1 4; do for C in 1 4 16 64; do
    bench "$r" - ginproxy "nthr${NT}_c${C}_t256" NCCL_GIN_TYPE=2 NCCL_GIN_PROXY_NTHREADS=$NT OMPI_MCA_coll_hcoll_enable=0 NCCL_IB_HCA=$NIC -- \
      "$GIN" --mode msgrate --bytes 8 --iters 1000 --ctas $C --threads 256 --contexts 1
  done; done
  echo "== rep$r GDAKI plain/dbagg, ctx = CTAs, 8 threads $(date -u +%H:%M:%S)" >&2
  for C in 1 2 4 8 16 32 64 128; do
    for D in 1 2; do
      N=$([[ $D == 1 ]] && echo plain || echo dbagg)
      bench "$r" - gdaki "${N}_ctx${C}_c${C}_t8" NCCL_GIN_TYPE=3 OMPI_MCA_coll_hcoll_enable=0 NCCL_IB_HCA=$NIC -- \
        "$GIN" --mode msgrate --bytes 8 --iters 4000 --ctas $C --threads 8 --contexts $C --disc $D
    done
  done
  echo "== rep$r GDAKI placement: 16 contexts shared GPU-wide by 1..16 CTAs $(date -u +%H:%M:%S)" >&2
  for T in 8 256; do for C in 1 2 4 8 16; do
    bench "$r" - gdaki "plain_ctx16shared_c${C}_t${T}" NCCL_GIN_TYPE=3 OMPI_MCA_coll_hcoll_enable=0 NCCL_IB_HCA=$NIC -- \
      "$GINT" --mode msgrate --bytes 8 --iters 4000 --ctas $C --threads $T --contexts 16 --disc 1 --ctxmap thread
  done; done
}

echo "== rate_ctas pair=$PAIR init=$INIT reps=$REPS -> $OUT" >&2
for r in $(seq 1 "$REPS"); do
  echo "===== REP $r/$REPS $(date -u +%H:%M:%S) =====" >&2
  one_rep "$r"
done
echo "===== rate_ctas done -> $OUT" >&2
