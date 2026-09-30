#!/usr/bin/env bash
# E4 -- RC vs DC at the mechanism level. mini-gda with identical software on
# both transports:
#   (a) single submitter: put+CQE (lat) and issue, RC vs DC, K=1 DCT
#       -> the address-vector segment cost (ds 3 -> 4, one WQEBB either way)
#   (b) destination switching: one DCI alternating over K DCTs vs one thread
#       round-robining over K RC QPs, K in 1 2 4 8 32 -> cost per switch
#   (c) rate vs submitters: S CTAs x 1 QP/DCI each, RC vs DC
#   (d) library datapoint: NVSHMEM DC with exclusive DCIs vs RC at matched
#       submitter count (NUM_DCI >= CTAs so no DCI sharing policy is involved)
#   (e) host control: ib_write_bw -c DC vs RC on the same pair (perftest)
# The context-footprint run (DC on P-H100 across many PEs) is run_icm_mn5_stage2.sh
# with NVSHMEM_IBGDA_DCI_MAP_BY/NUM_DCI set for exclusive DCIs.
# Usage: JOBID=<id> NODES=... REPS=3 scripts/rate/run_dc.sh
set -uo pipefail
HERE="$(cd "$(dirname "$0")/../.." && pwd)"
source "$HERE/env/nvshmem345_env.sh"
JOBID=${JOBID:-${SLURM_JOB_ID:-}}; NODES=${NODES:-}; REPS=${REPS:-3}; DEV=${DEV:-mlx5_0}
STAMP=${STAMP:-$(date -u +%Y%m%dT%H%M%SZ)}
OUT="$HERE/results/dc/$STAMP"; mkdir -p "$OUT"; RAW="$OUT/raw.log"
SRUN="srun ${JOBID:+--jobid=$JOBID} --mpi=pmix ${NODES:+-w $NODES} -N2 --ntasks-per-node=1 \
      --gpus-per-task=1 --overlap --export=ALL"
MGDA=${MGDA:-$HERE/Experiments/mgda_bench_o2p1}; NV=${NV:-$HERE/Experiments/ibgda_bench_345}
LAT="$OUT/e4_lat.csv"; RATE="$OUT/e4_rate.csv"
echo "impl,host,mode,uar,fence,sqloc,inline,bytes,iter,dev_ns,wqe_ctr,spins,transport,dcts,submitters,db_order,poll_order,rep,cfg" > "$LAT"
echo "impl,host,mode,uar,fence,sqloc,inline,bytes,qps,posts,batch,elapsed_ns,mops,sm_mhz,transport,dcts,submitters,db_order,poll_order,rep,cfg" > "$RATE"
mg() {  # mg <csv> <cfg> <args...>
  local csv=$1 cfg=$2; shift 2
  for r in $(seq 1 "$REPS"); do
    echo "### rep=$r $cfg | $*" >> "$RAW"
    ( timeout 600 $SRUN "$MGDA" --dev $DEV "$@" 2>>"$RAW" ) | grep ^minigda | sed "s/\$/,$r,$cfg/" >> "$csv"
  done
}
echo "== (a) single submitter, RC vs DC" >&2
for T in rc dc; do
  mg "$LAT" "a_$T" --transport $T --mode lat   --bytes 8 --inline on --iters 20000 --dcts 1
  mg "$LAT" "a_$T" --transport $T --mode issue --bytes 8 --inline on --iters 20000 --dcts 1
  for BY in 64 512 4096; do mg "$LAT" "a_$T" --transport $T --mode lat --bytes $BY --iters 10000 --dcts 1; done
  mg "$RATE" "a_$T" --transport $T --mode msgrate --bytes 8 --inline on --posts 65536 --qps 1 --dcts 1
done
echo "== (b) destination switching" >&2
for K in 1 2 4 8 32; do
  mg "$LAT"  "b_dc_k$K" --transport dc --mode lat     --bytes 8 --inline on --iters 20000 --qps 1 --dcts $K
  mg "$RATE" "b_dc_k$K" --transport dc --mode msgrate --bytes 8 --inline on --posts 65536 --qps 1 --dcts $K
  mg "$RATE" "b_rc_k$K" --transport rc --mode msgrate --bytes 8 --inline on --posts 65536 --qps $K --rr on
done
echo "== (c) rate vs submitters, one QP/DCI each" >&2
for S in 1 2 4 8 16 32 64; do
  mg "$RATE" "c_rc" --transport rc --mode msgrate --bytes 8 --inline on --posts 65536 --qps $S
  mg "$RATE" "c_dc" --transport dc --mode msgrate --bytes 8 --inline on --posts 65536 --qps $S --dcts 1
done
echo "== (d) NVSHMEM DC exclusive DCIs vs RC" >&2
HDR="mode,host,transport,bytes,ctas,threads,iters,msgs,ms,mmps,gbps,p50_ns,p99_ns,pe,\
sm_mhz,min_ns,p10_ns,p90_ns,p999_ns,max_ns,mean_ns,p50_first_ns,bg_ctas,bg_mmps"
NVCSV="$OUT/e4_nvshmem.csv"; echo "$HDR,rep,cfg" > "$NVCSV"
nv() {  # nv <cfg> <env...> -- <args...>
  local cfg=$1; shift; local envs=(); while [[ "$1" != "--" ]]; do envs+=("$1"); shift; done; shift
  for r in $(seq 1 "$REPS"); do
    echo "### rep=$r nvshmem $cfg ${envs[*]} | $*" >> "$RAW"
    ( for e in "${envs[@]}"; do export "$e"; done
      timeout 600 $SRUN "$NV" "$@" 2>>"$RAW" ) | grep -E "^(msgrate|put_lat|rtt)" | sed "s/\$/,$r,$cfg/" >> "$NVCSV"
  done
}
for C in 1 4 16 64; do
  # DC: one exclusive DCI per CTA (NUM_DCI >= CTAs, map by cta), DCTs per PE = 1
  nv "dc_excl_c$C" NVSHMEM_REMOTE_TRANSPORT=ibgda NVSHMEM_IB_ENABLE_IBGDA=1 NVSHMEM_IBGDA_NUM_RC_PER_PE=0 \
     NVSHMEM_IBGDA_NUM_DCI=$C NVSHMEM_IBGDA_DCI_MAP_BY=cta NVSHMEM_IBGDA_NUM_DCT=1 -- \
     --mode msgrate --bytes 8 --iters 1000 --ctas $C --threads 256
  nv "rc_c$C" NVSHMEM_REMOTE_TRANSPORT=ibgda NVSHMEM_IB_ENABLE_IBGDA=1 NVSHMEM_IBGDA_NUM_RC_PER_PE=$C -- \
     --mode msgrate --bytes 8 --iters 1000 --ctas $C --threads 256
done
nv "dc_excl_lat" NVSHMEM_REMOTE_TRANSPORT=ibgda NVSHMEM_IB_ENABLE_IBGDA=1 NVSHMEM_IBGDA_NUM_RC_PER_PE=0 \
   NVSHMEM_IBGDA_NUM_DCI=1 NVSHMEM_IBGDA_NUM_DCT=1 -- --mode put_lat --bytes 8 --iters 5000 --boost-ms 200
nv "rc_lat" NVSHMEM_REMOTE_TRANSPORT=ibgda NVSHMEM_IB_ENABLE_IBGDA=1 -- --mode put_lat --bytes 8 --iters 5000 --boost-ms 200
# Env names checked against NVSHMEM main ibgda.cpp (IBGDA_NUM_DCI, IBGDA_NUM_DCT,
# IBGDA_DCI_MAP_BY, IBGDA_NUM_SHARED_DCI; "IBGDA_NUM_RC_PER_PE < 1 indicates DCI
# rather than RC"). Re-check on 3.4.5 via NVSHMEM_INFO=1 if a run falls back to RC.
# With NUM_SHARED_DCI=0 (default) every DCI is exclusive; add
# NVSHMEM_IBGDA_NUM_SHARED_DCI=1 NVSHMEM_IBGDA_NUM_DCI=1 for the old "one shared DCI"
# cliff point.
echo "== (e) host control: perftest" >&2
if command -v ib_write_bw >/dev/null; then
  H=( $(scontrol show hostnames "${NODES:-${SLURM_JOB_NODELIST:-}}" | tr ',' '\n') )
  SR1="srun ${JOBID:+--jobid=$JOBID} -N1 -n1 --overlap --export=ALL"
  for T in RC DC; do
    $SR1 -w "${H[1]}" bash -c "ib_write_bw -d $DEV -s 8 -n 200000 -c $T -F" > "$OUT/perftest_${T}_server.log" 2>&1 &
    sleep 3
    $SR1 -w "${H[0]}" bash -c "ib_write_bw -d $DEV -s 8 -n 200000 -c $T -F ${H[1]}" > "$OUT/perftest_${T}_client.log" 2>&1
    wait
  done
fi
echo "===== E4 done -> $OUT" >&2
