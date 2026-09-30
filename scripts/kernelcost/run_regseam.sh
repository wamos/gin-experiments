#!/usr/bin/env bash
# R2 (results/regcost_review/<stamp>/r2_seam): execution cost of a communication
# seam inside fixed useful work, four submission arms on one pinned node pair.
#
#   JOBID=<id> OUT=<dir> [INIT=kolyoz59 TGT=kolyoz58] [REPEATS=3] \
#   [LEGS="mgda mproxy 372r 372i gin231"] [SMOKE=1] scripts/kernelcost/run_regseam.sh
#
# Arms (all --mode seam, same regseam.cuh kernel, same grid/tpb/work):
#   mgda    Experiments/mgda_bench_seam    in-kernel WQE+doorbell, QP per CTA (o5p2d)
#   mproxy  Experiments/mproxy_bench_seam  16 B descriptor into a host ring, 4 pinned
#                                          workers x 4 rings, chain 16, GDRCopy completion
#   372r    Experiments/regcost_372r       NVSHMEM 3.7.2 -rdc put_nbi (+quiet in the wait arm)
#   372i    Experiments/regcost_372i       NVSHMEM 3.7.2 device-inlined, same calls
#   gin231  Experiments/regcost_gin231     NCCL 2.31.2 GDAKI put+flushAsync (+wait)
# Repeats are the outer loop; legs interleave inside. Wire counters on both
# nodes bracket every leg. INIT is rank 0 (the submitting GPU) via a hostfile.
set -uo pipefail
HERE="$(cd "$(dirname "$0")/../.." && pwd)"
JOBID=${JOBID:?}
OUT=${OUT:?}
INIT=${INIT:-kolyoz59}
TGT=${TGT:-kolyoz58}
REPEATS=${REPEATS:-3}
LEGS=${LEGS:-"mgda mproxy 372r 372i gin231"}
RC_PER_PE=${RC_PER_PE:-16}
GIN_NCTX=${GIN_NCTX:-32}
SUFFIX=${SUFFIX:-}          # appended to leg names in file names (e.g. _rc128, _stream)
E=$HERE/Experiments
mkdir -p "$OUT/static"
RAW="$OUT/raw.log"
if [[ -n "${SMOKE:-}" ]]; then
  SEAM=${SEAM:-"--seam-grid 528 --seam-tpb 256 --seam-iters 3 --seam-rounds 20000 --seam-nlive 8 --seam-bytes 8,7168 --seam-nev 0,4 --seam-variants 0,1,2,3"}
else
  SEAM=${SEAM:-"--seam-grid 528 --seam-tpb 256 --seam-iters 20 --seam-rounds 60000 --seam-nlive 8,16,48 --seam-bytes 8,7168 --seam-nev 0,1,4,16 --seam-variants 0,1,2,3"}
fi
PROXY_FLAGS=${PROXY_FLAGS:-"--threads 4 --rings 32 --chain 16 --cpu-base 8 --push plain --inline off --consumed-cache on --producer atomic --compl gpu --sig-every 64"}

printf '%s\n%s\n' "$INIT" "$TGT" > "$OUT/hostfile"; export SLURM_HOSTFILE="$OUT/hostfile"
SRUN="srun --jobid=$JOBID --mpi=pmix -m arbitrary -N2 -n2 --ntasks-per-node=1 --gpus-per-task=1 --overlap --export=ALL"

{
  echo "### run_regseam $(date -u +%FT%TZ) JOBID=$JOBID INIT=$INIT TGT=$TGT REPEATS=$REPEATS LEGS='$LEGS'"
  echo "### SEAM='$SEAM'"; echo "### PROXY_FLAGS='$PROXY_FLAGS' RC_PER_PE=$RC_PER_PE"
  for b in mgda_bench_seam mproxy_bench_seam regcost_372r regcost_372i regcost_gin231; do
    echo "### bin $(md5sum $E/$b | cut -c1-12) $(stat -c %y $E/$b | cut -c1-19) $b"
  done
  echo "### src $(md5sum $E/regseam.cuh $E/mgda_host.cpp $E/mgda_device.cuh $E/mini_proxy/mproxy_host.cpp $E/mini_proxy/mproxy_device.cuh $E/regcost_bench.cu | awk '{print $1" "$2}' | tr '\n' ';')"
  echo "### git $(git -C $HERE rev-parse --short HEAD) dirty=$(git -C $HERE status --short | wc -l)"
} >> "$RAW"
(cd "$E" && python3 capture_seam_static.py "$OUT/static" mgda_bench_seam mproxy_bench_seam regcost_372r regcost_372i regcost_gin231) >> "$RAW" 2>&1 \
  || { echo "### SEAM SASS GATE FAIL" >> "$RAW"; echo "SASS gate FAIL, see $RAW" >&2; exit 1; }

snap() {
  local label=$1
  for node in $INIT $TGT; do
    srun --jobid=$JOBID -w "$node" -N1 -n1 --overlap --export=ALL bash -c '
      for d in /sys/class/infiniband/mlx5_*; do
        echo "'"$label"',$(hostname),$(basename $d),$(cat $d/ports/1/counters/port_xmit_packets),$(cat $d/ports/1/counters/port_rcv_packets),$(cat $d/ports/1/counters/port_xmit_data)"; done
      nvidia-smi --query-compute-apps=pid,process_name,used_memory --format=csv,noheader | sed "s/^/'"$label"',$(hostname),apps,/"
      nvidia-smi --query-gpu=index,clocks.sm --format=csv,noheader | sed "s/^/'"$label"',$(hostname),clk,/"' </dev/null 2>>"$RAW"
  done >> "$OUT/wire_counters.csv"
}

leg() {  # leg <name> <rep>
  local name=$1 rep=$2 csv="$OUT/seam_${1}${SUFFIX}_rep${2}.csv" err="$OUT/seam_${1}${SUFFIX}_rep${2}.err"
  echo "-- $(date -u +%T) $name rep=$rep" >&2
  echo "### $(date -u +%T) leg=$name rep=$rep" >> "$RAW"
  snap "pre_${name}_r${rep}"
  case $name in
    mgda)   timeout 2400 $SRUN $E/mgda_bench_seam --mode seam --dev auto $SEAM > "$csv" 2> "$err" ;;
    mproxy) timeout 2400 $SRUN $E/mproxy_bench_seam --mode seam --dev mlx5_0 $PROXY_FLAGS $SEAM > "$csv" 2> "$err" ;;
    372r)   ( source "$HERE/env/nvshmem372_env.sh"; export NVSHMEM_IBGDA_NUM_RC_PER_PE=$RC_PER_PE
              timeout 2400 $SRUN $E/regcost_372r --mode seam $SEAM > "$csv" 2> "$err" ) ;;
    372i)   ( source "$HERE/env/nvshmem372i_env.sh"; export NVSHMEM_IBGDA_NUM_RC_PER_PE=$RC_PER_PE
              timeout 2400 $SRUN $E/regcost_372i --mode seam $SEAM > "$csv" 2> "$err" ) ;;
    gin231) ( source "$HERE/env/nccl231_gin_env.sh"
              timeout 2400 $SRUN $E/regcost_gin231 --mode seam --seam-gin-nctx $GIN_NCTX $SEAM > "$csv" 2> "$err" ) ;;
  esac
  local rc=$?
  snap "post_${name}_r${rep}"
  local rows=$(grep -c '^seam,' "$csv" || true) inval=$(awk -F, '$1=="seam" && $(NF-1)==0' "$csv" | wc -l)
  echo "   rc=$rc rows=$rows invalid=$inval" >&2
  echo "### rc=$rc rows=$rows invalid=$inval" >> "$RAW"
  grep -hE 'AFFINITY|SEAMWORKER|VALIDATE|GEOM|ginType|\[mgda\] host=|error|FAIL|Abort' "$err" | head -20 >> "$RAW"
}

for rep in $(seq 1 $REPEATS); do
  for l in $LEGS; do leg "$l" "$rep"; done
done
echo "### done $(date -u +%FT%TZ)" >> "$RAW"
echo "done -> $OUT" >&2
