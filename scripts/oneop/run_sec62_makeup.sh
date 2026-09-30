#!/usr/bin/env bash
# Re-run every cell of a sec62 / sec62b pass that GAVE UP (two stalled srun
# attempts in a row), with the same rep/pair/cfg tags, so the analyzers see
# three repeats. Parses "### cell=N rep=R <stack>/<cfg> | <cmd>" lines that
# are followed by a "### GAVE UP" for the same command. The library cells'
# environment is not in raw.log, so it is rebuilt here from the stack tag
# exactly as run_sec62.sh sets it.
#
#   JOBID=<id> PAIR=kolyoz59,kolyoz60 scripts/oneop/run_sec62_makeup.sh <outdir> [--dry]
set -uo pipefail
HERE="$(cd "$(dirname "$0")/../.." && pwd)"
OUT=${1:?outdir}; DRY=${2:-}
JOBID=${JOBID:-${SLURM_JOB_ID:-}}
PAIR=${PAIR:-kolyoz59,kolyoz60}; PAIRTAG=${PAIR//,/-}
NIC=${NIC:-mlx5_0}; TO=${TO:-120}
RAW="$OUT/raw_makeup.log"
SRUN="srun ${JOBID:+--jobid=$JOBID} --mpi=pmix -w $PAIR -N2 --ntasks-per-node=1 \
      --gpus-per-task=1 --overlap --export=ALL"
# 2026-09-15: INIT=<node> makes that node rank 0 via a hostfile (as run_sec62.sh does for BIG-RERUN);
# without it srun's -w normalisation would silently swap the initiator on a 58/59 pair.
if [[ -n "${INIT:-}" ]]; then
  _TGT=$(echo "$PAIR" | tr ',' '\n' | grep -v "^$INIT$" | head -1)
  printf '%s\n%s\n' "$INIT" "$_TGT" > "$OUT/hostfile_makeup"; export SLURM_HOSTFILE="$OUT/hostfile_makeup"
  SRUN="srun ${JOBID:+--jobid=$JOBID} --mpi=pmix -m arbitrary -N2 -n2 --ntasks-per-node=1 --gpus-per-task=1 --overlap --export=ALL"
fi
MLAT="$OUT/minigda_lat.csv"
LIB="$OUT/lib.csv"; [[ -f "$LIB" ]] || LIB="$OUT/proxy.csv"
MRATE="$OUT/minigda_rate.csv"

run_retry() {  # run_retry <outcsv> <grep-re> <suffix> -- <cmd...>
  local ocsv=$1 re=$2 sfx=$3; shift 3; [[ "$1" == "--" ]] && shift
  local before after a
  for a in 1 2 3; do
    before=$(wc -l < "$ocsv")
    ( timeout "$TO" $SRUN "$@" </dev/null 2>>"$RAW" ) | grep -E "$re" | sed "s/\$/$sfx/" >> "$ocsv"
    after=$(wc -l < "$ocsv")
    [[ "$after" -gt "$before" ]] && return 0
    echo "### EMPTY attempt $a: $*" >> "$RAW"; sleep 5
  done
  echo "### GAVE UP (makeup): $*" >> "$RAW"; return 1
}

# stack -> (env file | -) and the exports run_sec62.sh applied
stack_env() {  # prints: <envfile> <exports...>
  case "$1" in
    gdaki)     echo "- NCCL_GIN_TYPE=3 OMPI_MCA_coll_hcoll_enable=0 NCCL_IB_HCA=$NIC" ;;
    ginproxy)  echo "- NCCL_GIN_TYPE=2 NCCL_GIN_PROXY_NTHREADS=1 OMPI_MCA_coll_hcoll_enable=0 NCCL_IB_HCA=$NIC" ;;
    ibgda|ibgda_int)
      if [[ "$2" == rc16_* ]]; then echo "env/nvshmem372_env.sh NVSHMEM_HCA_LIST=$NIC:1 NVSHMEM_IBGDA_NUM_RC_PER_PE=16 NVSHMEM_IB_ENABLE_IBGDA=1"
      else echo "env/nvshmem372_env.sh NVSHMEM_HCA_LIST=$NIC:1 NVSHMEM_IBGDA_NUM_RC_PER_PE=2 NVSHMEM_IB_ENABLE_IBGDA=1"; fi ;;
    ibrc)      echo "env/nvshmem372_env.sh NVSHMEM_HCA_LIST=$NIC:1 NVSHMEM_IB_ENABLE_IBGDA=0 NVSHMEM_REMOTE_TRANSPORT=ibrc" ;;
    mproxy)    echo "-" ;;
    *)         echo "?" ;;
  esac
}
# grep regex for the row a stack emits (as in run_sec62.sh / run_sec62b.sh)
stack_re() {
  case "$1" in
    gdaki|ginproxy) echo "^gin_" ;;  mproxy) echo "^mproxy_" ;;
    ibgda|ibrc)  case "$2" in *wqecost*) echo "^wqecost";; *p_lat*) echo "^p_lat";; *put_lat*) echo "^put_lat";; *rtt*) echo "^rtt";; esac ;;
    ibgda_int)   case "$2" in *internal_cost*) echo "^internal_cost";; *) echo "^internal_lat";; esac ;;
  esac
}

# A GAVE UP belongs to the nearest preceding "### cell=" header: cells recur
# in every repeat and gdaki/ginproxy share a command line, so the text of the
# command alone cannot identify the cell.
mapfile -t LINES < <(cat "$OUT"/raw.log 2>/dev/null)
n=0; hdr=""
for l in "${LINES[@]}"; do
  [[ "$l" == "### cell="* ]] && { hdr=${l%% | *}; continue; }
  [[ "$l" == "### GAVE UP after 2 attempts: "* ]] || continue
  key=${l#\#\#\# GAVE UP after 2 attempts: }
  [[ -n "$hdr" ]] || continue
  rep=$(sed -n 's/.*rep=\([0-9]*\).*/\1/p' <<<"$hdr")
  tag=${hdr##* }                               # minigda/o0p0/ptr8 | gdaki/pv_issue | minigda-rate/cfg
  n=$((n+1))
  case "$tag" in
    minigda/*)  IFS=/ read -r _ name cfg <<<"$tag"
      echo "makeup $n: rep=$rep minigda $name $cfg :: $key"
      [[ -n "$DRY" ]] || run_retry "$MLAT" "^minigda" ",$rep,$PAIRTAG,$name,$cfg" -- $key ;;
    minigda-rate/*) cfg=${tag#*/}
      echo "makeup $n: rep=$rep minigda-rate $cfg :: $key"
      [[ -n "$DRY" ]] || run_retry "$MRATE" "^minigda" ",$rep,$PAIRTAG,$cfg" -- $key ;;
    mproxy/*)   cfg=${tag#*/}
      echo "makeup $n: rep=$rep mproxy $cfg :: $key"
      [[ -n "$DRY" ]] || run_retry "$LIB" "^mproxy_" ",$rep,$PAIRTAG,mproxy,$cfg" -- $key ;;
    */*)        IFS=/ read -r stack cfg <<<"$tag"
      read -r envf exports <<<"$(stack_env "$stack" "$cfg")"
      re=$(stack_re "$stack" "$cfg")
      echo "makeup $n: rep=$rep $stack $cfg env=[$envf $exports] re=$re :: $key"
      [[ -n "$DRY" ]] && continue
      ( [[ "$envf" != - ]] && source "$HERE/$envf"
        [[ -n "$exports" ]] && eval "export $exports"
        run_retry "$LIB" "$re" ",$rep,$PAIRTAG,$stack,$cfg" -- $key ) ;;
  esac
done
echo "== makeup: $n cells $(date -u +%H:%M:%S)"
