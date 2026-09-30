#!/usr/bin/env bash
# Latency-regime driver. It covers the axes where the quantity of interest is
# time-per-operation, including the ones the first pass never measured:
#
#   1a    per-op latency + issue cost, now with full tails and an --inflight
#         sweep that proves the issue cost is not SQ back-pressure
#   rtt   true ping-pong RTT vs payload -- the quantity published IBGDA/IBRC/
#         GDAKI RTT numbers refer to. put_lat is NOT that quantity.
#   ll    latency vs offered load: an RTT probe alongside N background CTAs
#   sig   put_signal (the EP dispatch primitive) vs put+quiet vs p vs RTT
#   qpl   per-op latency vs QP count -- nvshmemi_ibgda_quiet walks every QP,
#         so the QP count tuned for throughput is paid back in latency
#   tax   three-stack decomposition: mini-gda floor / internal API / public API
#
# Every configuration runs REPS times, so the analysis can report the median
# across repeats and the spread, because the first pass found an 18% difference between
# node pairs that a single run reports as a clean number.
#
# Usage: JOBID=<id> NODES=kolyoz41,kolyoz58 scripts/oneop/run_lat.sh 1a rtt ll sig qpl tax
set -uo pipefail
HERE="$(cd "$(dirname "$0")/../.." && pwd)"
NVENV=${NVENV:-env/nvshmem345_env.sh}
source "$HERE/$NVENV"
JOBID=${JOBID:-${SLURM_JOB_ID:-}}
NODES=${NODES:-}
REPS=${REPS:-3}
STAMP=${STAMP:-$(date -u +%Y%m%dT%H%M%SZ)}
BIN=${BIN:-$HERE/Experiments/ibgda_bench_345}
BIN_INT=${BIN_INT:-$HERE/Experiments/ibgda_bench_int345}
MGDA=${MGDA:-$HERE/Experiments/mgda_bench_f2}
DEV=${DEV:-mlx5_0}
# Launcher. srun on the SLURM clusters this suite was written for; set LAUNCH_TPL
# to run anywhere else (see env/nvshmem372_b200.sh). %NP expands to the total rank
# count, %N to ranks per node -- the two the srun form spells -N2 --ntasks-per-node.
launcher() {
  local n=$1
  if [[ -n "${LAUNCH_TPL:-}" ]]; then
    local t=${LAUNCH_TPL//%NP/$((2 * n))}; echo "${t//%N/$n}"
  else
    echo "srun ${JOBID:+--jobid=$JOBID} --mpi=pmix ${NODES:+-w $NODES} -N2 \
          --ntasks-per-node=$n --gpus-per-task=1 --overlap --export=ALL"
  fi
}
SRUN="$(launcher 1)"

HDR="mode,host,transport,bytes,ctas,threads,iters,msgs,ms,mmps,gbps,p50_ns,p99_ns,pe,\
sm_mhz,min_ns,p10_ns,p90_ns,p999_ns,max_ns,mean_ns,p50_first_ns,bg_ctas,bg_mmps"

# bench <extra_env...> -- <bench args...>  -> REPS CSV rows, rep index appended
bench() {
  local envs=(); while [[ "$1" != "--" ]]; do envs+=("$1"); shift; done; shift
  local r
  for r in $(seq 1 "$REPS"); do
    echo "### rep=$r ${envs[*]} | $*" >>"$RAW"
    ( for e in "${envs[@]}"; do export "$e"; done
      timeout 600 $SRUN "$USEBIN" "$@" 2>>"$RAW" ) \
      | grep -E "^(msgrate|put_lat|p_lat|sig_lat|wqecost|rtt|latload|internal_)" \
      | sed "s/\$/,$r/"
  done
}
ibgda_off() { [[ "$1" == ibrc ]] && echo 0 || echo 1; }
TUNED=(NVSHMEM_IBGDA_NUM_RC_PER_PE=16 NVSHMEM_IBGDA_RC_MAP_BY=cta)

for AXIS in "$@"; do
OUT="$HERE/results/lat${AXIS}/$STAMP"; mkdir -p "$OUT"; RAW="$OUT/raw.log"
USEBIN="$BIN"
echo "===== lat axis $AXIS -> $OUT (REPS=$REPS nodes=${NODES:-auto})" >&2

case "$AXIS" in

# --- 1a: per-op latency and issue cost, with tails and a back-pressure control
1a) CSV="$OUT/lat1a.csv"; echo "$HDR,rep" > "$CSV"
   for T in ibgda ibrc; do
     for BY in 8 64 512 2048 8192 65536; do
       echo "-- $T put_lat $BY" >&2
       # Raw per-iteration samples at 8 B only; that is the size the CDF figure
       # uses and the dumps are one file per rep otherwise.
       D=(); [[ $BY == 8 ]] && D=(--dump "$OUT/dump_${T}_put_lat_8.txt")
       bench NVSHMEM_REMOTE_TRANSPORT=$T NVSHMEM_IB_ENABLE_IBGDA=$(ibgda_off $T) -- \
         --mode put_lat --bytes $BY --iters 2000 --boost-ms 200 "${D[@]}" >> "$CSV"
     done
     bench NVSHMEM_REMOTE_TRANSPORT=$T NVSHMEM_IB_ENABLE_IBGDA=$(ibgda_off $T) -- \
       --mode p_lat --bytes 8 --iters 2000 --boost-ms 200 >> "$CSV"
   done
   # Issue cost vs outstanding-work bound. inflight=1 leaves at most one WQE in
   # flight, so any difference from inflight=0 is SQ back-pressure, not issue cost.
   for T in ibgda ibrc; do for IF in 0 1 8 64; do
     echo "-- $T wqecost inflight=$IF" >&2
     bench NVSHMEM_REMOTE_TRANSPORT=$T NVSHMEM_IB_ENABLE_IBGDA=$(ibgda_off $T) -- \
       --mode wqecost --bytes 8 --iters 2000 --inflight $IF --boost-ms 200 \
       | sed "s/\$/,if$IF/" >> "$CSV"
   done; done ;;

# --- rtt: the published-RTT quantity, IBGDA vs IBRC vs tuned IBGDA
rtt) CSV="$OUT/latrtt.csv"; echo "$HDR,rep,cfg" > "$CSV"
   for BY in 8 64 512 2048 8192 65536; do
     echo "-- ibgda rtt $BY" >&2
     bench NVSHMEM_REMOTE_TRANSPORT=ibgda NVSHMEM_IB_ENABLE_IBGDA=1 -- \
       --mode rtt --bytes $BY --iters 2000 --boost-ms 200 \
       --dump "$OUT/dump_ibgda_rtt_${BY}.txt" | sed "s/\$/,ibgda/" >> "$CSV"
     echo "-- ibrc rtt $BY" >&2
     bench NVSHMEM_REMOTE_TRANSPORT=ibrc NVSHMEM_IB_ENABLE_IBGDA=0 -- \
       --mode rtt --bytes $BY --iters 2000 --boost-ms 200 \
       --dump "$OUT/dump_ibrc_rtt_${BY}.txt" | sed "s/\$/,ibrc/" >> "$CSV"
     echo "-- ibgda-tuned rtt $BY" >&2
     bench "${TUNED[@]}" -- \
       --mode rtt --bytes $BY --iters 2000 --boost-ms 200 \
       | sed "s/\$/,ibgda_rc16/" >> "$CSV"
   done ;;

# --- ll: latency vs offered load
ll) CSV="$OUT/latload.csv"; echo "$HDR,rep,cfg" > "$CSV"
   for BG in 0 1 2 4 8 16 32 64; do
     echo "-- ibgda bg=$BG" >&2
     bench NVSHMEM_REMOTE_TRANSPORT=ibgda NVSHMEM_IB_ENABLE_IBGDA=1 -- \
       --mode latload --bytes 8 --iters 1000 --bg-ctas $BG --boost-ms 200 \
       | sed "s/\$/,ibgda/" >> "$CSV"
     echo "-- ibgda-tuned bg=$BG" >&2
     bench "${TUNED[@]}" -- \
       --mode latload --bytes 8 --iters 1000 --bg-ctas $BG --boost-ms 200 \
       | sed "s/\$/,ibgda_rc16/" >> "$CSV"
     echo "-- ibrc bg=$BG" >&2
     bench NVSHMEM_REMOTE_TRANSPORT=ibrc NVSHMEM_IB_ENABLE_IBGDA=0 -- \
       --mode latload --bytes 8 --iters 1000 --bg-ctas $BG --boost-ms 200 \
       | sed "s/\$/,ibrc/" >> "$CSV"
   done ;;

# --- sig: the EP dispatch primitive against the plain put
sig) CSV="$OUT/latsig.csv"; echo "$HDR,rep,cfg" > "$CSV"
   for T in ibgda ibrc; do
     for M in put_lat sig_lat rtt; do
       for BY in 8 512 8192; do
         echo "-- $T $M $BY" >&2
         bench NVSHMEM_REMOTE_TRANSPORT=$T NVSHMEM_IB_ENABLE_IBGDA=$(ibgda_off $T) -- \
           --mode $M --bytes $BY --iters 2000 --boost-ms 200 \
           | sed "s/\$/,$T/" >> "$CSV"
       done
     done
   done ;;

# --- qpl: latency vs QP count. The tuned config that wins Axis 2/4t on
#     throughput makes nvshmemi_ibgda_quiet walk more QPs -- this prices it.
qpl) CSV="$OUT/latqp.csv"; echo "$HDR,rep,qp_mode,qp_count" > "$CSV"
   for N in 1 2 4 8 16 32; do
     echo "-- RC=$N put_lat" >&2
     bench NVSHMEM_IBGDA_NUM_RC_PER_PE=$N NVSHMEM_IBGDA_RC_MAP_BY=cta -- \
       --mode put_lat --bytes 8 --iters 2000 --boost-ms 200 \
       | sed "s/\$/,rc,$N/" >> "$CSV"
     echo "-- RC=$N rtt" >&2
     bench NVSHMEM_IBGDA_NUM_RC_PER_PE=$N NVSHMEM_IBGDA_RC_MAP_BY=cta -- \
       --mode rtt --bytes 8 --iters 2000 --boost-ms 200 \
       | sed "s/\$/,rc_rtt,$N/" >> "$CSV"
   done
   for N in 1 2 4 8 16 32; do
     echo "-- DCI=$N put_lat" >&2
     bench NVSHMEM_IBGDA_NUM_RC_PER_PE=0 NVSHMEM_IBGDA_NUM_DCI=$N -- \
       --mode put_lat --bytes 8 --iters 2000 --boost-ms 200 \
       | sed "s/\$/,dci,$N/" >> "$CSV"
   done ;;

# --- tax: Axis 12 three-stack decomposition at one QP-per-submitter topology
tax) CSV="$OUT/lattax.csv"; echo "$HDR,rep,stack" > "$CSV"
   USEBIN="$BIN_INT"
   for BY in 8 64 512 2048 8192; do
     echo "-- internal $BY" >&2
     bench "${TUNED[@]}" -- --mode internal_lat --bytes $BY --iters 2000 --boost-ms 200 \
       | sed "s/\$/,internal/" >> "$CSV"
     bench "${TUNED[@]}" -- --mode internal_cost --bytes $BY --iters 2000 --inflight 1 \
       --boost-ms 200 | sed "s/\$/,internal_cost/" >> "$CSV"
     echo "-- public $BY" >&2
     bench "${TUNED[@]}" -- --mode put_lat --bytes $BY --iters 2000 --boost-ms 200 \
       | sed "s/\$/,public/" >> "$CSV"
     bench "${TUNED[@]}" -- --mode wqecost --bytes $BY --iters 2000 --inflight 1 \
       --boost-ms 200 | sed "s/\$/,public_cost/" >> "$CSV"
   done
   # mini-gda floor, same payloads, on the same node pair. Per-iteration rows,
   # reduced to the same percentile set at analysis time.
   MG="$OUT/lattax_minigda"; mkdir -p "$MG"
   for BY in 8 64 512 2048 8192; do
     for r in $(seq 1 "$REPS"); do
       echo "-- minigda floor $BY rep=$r" >&2
       timeout 600 $SRUN "$MGDA" --dev "$DEV" --uar bf --mode lat --bytes "$BY" \
         --iters 5000 > "$MG/lat_${BY}_r${r}.csv" 2>>"$RAW"
     done
   done ;;

# --- a4: DeepEP's vendored single-QP quiet, measured.
#     Adds two completion disciplines to the internal stack: internal_vlat
#     (DeepEP's nvshmemi_ibgda_quiet(dst_pe,qp_id) ported verbatim) and
#     internal_sqlat (stock ibgda_quiet(qp) on the same single QP). Same pass,
#     same pair as the re-measured stock-quiet/public/rtt cells below, so the
#     deltas are valid within this file alone.
a4) CSV="$OUT/a4_quiet.csv"; echo "$HDR,rep,cfg,rc" > "$CSV"
   USEBIN="$BIN_INT"
   # (1) direct recovery at the tuned config, 8 B
   for M in internal_vlat internal_sqlat internal_lat; do
     echo "-- $M RC=16 8B" >&2
     bench "${TUNED[@]}" -- --mode $M --bytes 8 --iters 5000 --warmup 1000 \
       --boost-ms 200 | sed "s/\$/,$M,16/" >> "$CSV"
   done
   echo "-- put_lat (public) RC=16 8B" >&2
   bench "${TUNED[@]}" -- --mode put_lat --bytes 8 --iters 5000 --warmup 1000 \
     --boost-ms 200 | sed "s/\$/,public,16/" >> "$CSV"
   echo "-- rtt RC=16 8B" >&2
   bench "${TUNED[@]}" -- --mode rtt --bytes 8 --iters 5000 --warmup 1000 \
     --boost-ms 200 | sed "s/\$/,rtt,16/" >> "$CSV"
   # (2) payload-independence check for the vendored discipline
   for BY in 64 512 8192; do
     echo "-- internal_vlat RC=16 $BY" >&2
     bench "${TUNED[@]}" -- --mode internal_vlat --bytes $BY --iters 5000 \
       --warmup 1000 --boost-ms 200 | sed "s/\$/,internal_vlat,16/" >> "$CSV"
   done
   # (3) RC_PER_PE sweep: prediction -- vendored quiet flat like rtt, stock
   #     quiet degrades with the walk length. RC=16 covered by (1).
   for N in 1 2 4 8 32; do
     for M in internal_vlat internal_lat; do
       echo "-- $M RC=$N 8B" >&2
       bench NVSHMEM_IBGDA_NUM_RC_PER_PE=$N NVSHMEM_IBGDA_RC_MAP_BY=cta -- \
         --mode $M --bytes 8 --iters 5000 --warmup 1000 --boost-ms 200 \
         | sed "s/\$/,$M,$N/" >> "$CSV"
     done
     echo "-- rtt RC=$N 8B" >&2
     bench NVSHMEM_IBGDA_NUM_RC_PER_PE=$N NVSHMEM_IBGDA_RC_MAP_BY=cta -- \
       --mode rtt --bytes 8 --iters 5000 --warmup 1000 --boost-ms 200 \
       | sed "s/\$/,rtt,$N/" >> "$CSV"
   done ;;

*) echo "unknown lat axis $AXIS" >&2 ;;
esac
echo "===== lat axis $AXIS done: $(( $(wc -l < "$CSV") - 1 )) rows" >&2
done
