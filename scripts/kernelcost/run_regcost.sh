#!/usr/bin/env bash
# The resident-cost experiment: what a compute kernel pays for carrying the
# GPU network path, vs its own baseline register pressure. Replaces the
# earlier occ_bench measurement.
#
# Phases (default all):
#   static  capture_static.sh -- linked res-usage, per-TU spills, SASS
#           dormant-path gate (hard gate: dyn refuses to run on FAIL),
#           DeepEP shipped-kernel anchors. No GPU needed.
#   attrs   runtime cudaFuncGetAttributes + theoretical occupancy per kernel,
#           one rank, all builds (incl. the P2P-only control).
#   dyn     the dynamic matrix on a node pair: 372r / 372i / mgda,
#           tpb {256,512}, 3 repeats, wire-counter snapshots around each leg.
#
# Usage: JOBID=<id> NODES=kolyoz41,kolyoz58 scripts/kernelcost/run_regcost.sh [static attrs dyn]
set -uo pipefail
HERE="$(cd "$(dirname "$0")/../.." && pwd)"
JOBID=${JOBID:-${SLURM_JOB_ID:-}}
NODES=${NODES:-}
STAMP=${STAMP:-$(date -u +%Y%m%dT%H%M%SZ)}
OUT="$HERE/results/regcost/$STAMP"; mkdir -p "$OUT"; RAW="$OUT/raw.log"
E=$HERE/Experiments
REPEATS=${REPEATS:-3}

echo "### run_regcost $STAMP phases='${*:-static attrs dyn}' JOBID=$JOBID NODES=$NODES" >>"$RAW"
{ env | grep -E "^(NVSHMEM|SLURM_JOB_ID|CUDA)" ; echo "cmd: $0 $*"; } >>"$RAW" 2>&1

# launcher <ranks_total> -- srun on this cluster; LAUNCH_TPL elsewhere (B200).
launcher() {
  local n=$1
  if [[ -n "${LAUNCH_TPL:-}" ]]; then
    local t=${LAUNCH_TPL//%NP/$n}; echo "${t//%N/$((n > 1 ? 1 : n))}"
  elif (( n == 1 )); then
    echo "srun ${JOBID:+--jobid=$JOBID} --mpi=pmix ${NODES:+-w ${NODES%%,*}} -N1 \
          --ntasks-per-node=1 --gpus-per-task=1 --overlap --export=ALL"
  else
    echo "srun ${JOBID:+--jobid=$JOBID} --mpi=pmix ${NODES:+-w $NODES} -N2 \
          --ntasks-per-node=1 --gpus-per-task=1 --overlap --export=ALL"
  fi
}

# run <timeout_s> <nranks> <envfile|-> -- <bin> <args...>  (stdout passes through)
run() {
  local t=$1 n=$2 envf=$3; shift 4
  echo "### env=$envf ranks=$n | $* | timeout=${t}s" >>"$RAW"
  ( [[ "$envf" != "-" ]] && source "$HERE/$envf"
    timeout "$t" $(launcher "$n") "$@" 2>>"$RAW" )
  local rc=$?
  [[ $rc -ne 0 ]] && echo "### rc=$rc (124 = timeout)" >>"$RAW"
  return $rc
}

# Wire counters on both nodes (repo convention: srun, not ssh).
snap() {
  local label=$1
  for node in ${NODES//,/ }; do
    srun ${JOBID:+--jobid=$JOBID} -w "$node" -N1 -n1 --overlap --export=ALL \
      bash -c 'for d in /sys/class/infiniband/mlx5_*; do
                 echo "'"$label"',$(hostname),$(basename $d),$(cat $d/ports/1/counters/port_xmit_packets),$(cat $d/ports/1/counters/port_rcv_packets)";
               done' 2>>"$RAW"
  done >>"$OUT/wire_counters.csv"
}

for PHASE in "${@:-static attrs dyn}"; do
echo "===== phase $PHASE -> $OUT" >&2
case "$PHASE" in

static)
  (cd "$E" && OUT="$OUT" ./capture_static.sh) >>"$RAW" 2>&1
  rc=$?
  echo "  capture_static rc=$rc (nonzero = SASS gate FAIL)" >&2
  if (( rc != 0 )); then
    echo "### SASS GATE FAIL -- dynamic phase must not run" >>"$RAW"
    touch "$OUT/GATE_FAIL"
  fi
  ;;

attrs)
  for tag in 372r 372i 372p mgda gin231; do
    envf="env/nvshmem${tag/372r/372}_env.sh"
    [[ "$tag" == mgda ]] && envf="-"
    [[ "$tag" == gin231 ]] && envf="env/nccl231_gin_env.sh"
    run 300 1 "$envf" -- "$E/regcost_$tag" --mode attrs > "$OUT/attrs_$tag.csv"
    echo "  attrs_$tag.csv: $(grep -c ^attrs "$OUT/attrs_$tag.csv" || true) rows" >&2
  done
  for tag in 372r 372i 372p mgda dep345 gin231; do
    case "$tag" in
      372*) envf="env/nvshmem${tag/372r/372}_env.sh" ;;
      dep345) envf="env/nvshmem345_env.sh" ;;
      *) envf="-" ;;
    esac
    run 300 1 "$envf" -- "$E/regprim_$tag" > "$OUT/prim_$tag.csv"
    echo "  prim_$tag.csv: $(grep -c ^prim "$OUT/prim_$tag.csv" || true) rows" >&2
  done
  ;;

dyn)
  if [[ -e "$OUT/GATE_FAIL" ]]; then
    echo "  refusing: SASS gate failed in static phase" >&2; continue
  fi
  snap "pre_dyn"
  for rep in $(seq 1 "$REPEATS"); do
    for tag in ${TAGS:-372r 372i mgda gin231}; do
      envf="env/nvshmem${tag/372r/372}_env.sh"
      [[ "$tag" == mgda ]] && envf="-"
      [[ "$tag" == gin231 ]] && envf="env/nccl231_gin_env.sh"
      nranks=2; [[ "$tag" == mgda ]] && nranks=1
      for tpb in 256 512; do
        CSV="$OUT/run_${tag}_tpb${tpb}_rep${rep}.csv"
        echo "-- $tag tpb=$tpb rep=$rep" >&2
        run 1800 "$nranks" "$envf" -- "$E/regcost_$tag" \
          --mode run --tpb "$tpb" > "$CSV"
        n_rows=$(grep -c ^run "$CSV" || true)
        n_valid0=$(awk -F, '$1=="run" && $16==0' "$CSV" | wc -l)
        echo "   rows=$n_rows invalid=$n_valid0" >&2
        (( n_valid0 > 0 )) && echo "### VALIDATION FAILURES in $CSV" >>"$RAW"
      done
    done
  done
  snap "post_dyn"
  ;;

*) echo "unknown phase $PHASE" >&2 ;;
esac
done
echo "done -> $OUT" >&2
