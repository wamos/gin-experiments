#!/usr/bin/env bash
# P-RoCE T1 (2026-09-16): SM-clock sweep for GDAKI next to a same-session
# NVSHMEM 3.7.2 reference and the IBRC control, with the current pristine
# builds (the clock-fit table).
#
# Single node (fal-b200-b): PE0 = GPU4 + NIC4, PE1 = GPU5 + NIC5, P2P/SHM off,
# so every operation crosses the RoCE fabric (env/proce_rank_wrap.sh). Both
# GPUs are locked to the same clock (rtt runs kernels on both). Regression uses
# the in-kernel sm_mhz column, not the request (1965 is power-capped to ~1845).
#
# Design: REPS outer passes; within a pass the clock order and the cell order
# are shuffled (seeded, logged). Every cell: idle check on GPU4/5, NIC packet
# bracket on both NICs, one retry if it prints no row. Clocks are ALWAYS
# restored on exit.
#
#   [REPS=3] [FREQS="500 750 1000 1300 1650 1965"] [DRY=1] scripts/proce/run_proce_clock.sh
set -uo pipefail
HERE="$(cd "$(dirname "$0")/../.." && pwd)"
cd "$HERE"
source env/proce_env.sh
B=${B:-$HOME/proce_bin/b1}
REPS=${REPS:-3}
FREQS=${FREQS:-"500 750 1000 1300 1650 1965"}
GPUS=${GPUS:-4,5}
ITERS=${ITERS:-5000}
SEED=${SEED:-20260916}
STAMP=${STAMP:-$(date -u +%Y%m%dT%H%M%SZ)}
OUT=${OUT:-$HERE/results/proce/t1_clock/$STAMP}
export PROCE_GPUS=$GPUS PROCE_NICS=${PROCE_NICS:-4,5}
NICDEVS=(rocep198s0 rocep199s0)

NA="--bytes 8 --iters $ITERS --boost-ms 200"
GA="--bytes 8 --iters $ITERS --warmup 1000 --boost-ms 200 --contexts 1"
# cell|stack|env|grep|binary args
CELLS=(
  "gdaki_pv_issue|gdaki|NCCL_GIN_TYPE=3|^gin_|$B/gin_bench --mode issue $GA --putvalue"
  "gdaki_pv_putc|gdaki|NCCL_GIN_TYPE=3|^gin_|$B/gin_bench --mode putc $GA --putvalue"
  "gdaki_ptr_issue|gdaki|NCCL_GIN_TYPE=3|^gin_|$B/gin_bench --mode issue $GA"
  "gdaki_ptr_putc|gdaki|NCCL_GIN_TYPE=3|^gin_|$B/gin_bench --mode putc $GA"
  "gdaki_rtt|gdaki|NCCL_GIN_TYPE=3|^gin_|$B/gin_bench --mode rtt $GA"
  "ibgda_wqecost0|ibgda|NVSHMEM_IBGDA_NUM_RC_PER_PE=2|^wqecost|$B/ibgda_bench --mode wqecost --inflight 0 $NA"
  "ibgda_wqecost1|ibgda|NVSHMEM_IBGDA_NUM_RC_PER_PE=2|^wqecost|$B/ibgda_bench --mode wqecost --inflight 1 $NA"
  "ibgda_put_lat|ibgda|NVSHMEM_IBGDA_NUM_RC_PER_PE=2|^put_lat|$B/ibgda_bench --mode put_lat $NA"
  "ibgda_rtt|ibgda|NVSHMEM_IBGDA_NUM_RC_PER_PE=2|^rtt|$B/ibgda_bench --mode rtt $NA"
  "ibgda_internal_lat|ibgda_int|NVSHMEM_IBGDA_NUM_RC_PER_PE=2|^internal_lat|$B/ibgda_bench_int --mode internal_lat $NA"
  "ibgda_internal_cost1|ibgda_int|NVSHMEM_IBGDA_NUM_RC_PER_PE=2|^internal_cost|$B/ibgda_bench_int --mode internal_cost --inflight 1 $NA"
  "ibrc_put_lat|ibrc|NVSHMEM_IB_ENABLE_IBGDA=0 NVSHMEM_REMOTE_TRANSPORT=ibrc|^put_lat|$B/ibgda_bench --mode put_lat $NA"
  "ibrc_wqecost1|ibrc|NVSHMEM_IB_ENABLE_IBGDA=0 NVSHMEM_REMOTE_TRANSPORT=ibrc|^wqecost|$B/ibgda_bench --mode wqecost --inflight 1 $NA"
)

shuf_seeded() { python3 -c "import random,sys; r=random.Random(int(sys.argv[1])); x=sys.argv[2:]; r.shuffle(x); print(' '.join(x))" "$@"; }

if [[ -n "${DRY:-}" ]]; then
  for r in $(seq 1 "$REPS"); do
    for F in $(shuf_seeded "$SEED$r" $FREQS); do
      for i in $(shuf_seeded "$SEED$r$F" $(seq 0 $((${#CELLS[@]} - 1)))); do
        echo "rep=$r f=$F ${CELLS[$i]}"; done; done; done
  exit 0
fi

mkdir -p "$OUT/raw"
LIB="$OUT/lib.csv"; WIRE="$OUT/wire.csv"; CELLCSV="$OUT/cells.csv"
echo "mode,host,transport,bytes,ctas,threads,iters,msgs,ms,mmps,gbps,p50_ns,p99_ns,pe,sm_mhz,min_ns,p10_ns,p90_ns,p999_ns,max_ns,mean_ns,p50_first_ns,bg_ctas,bg_mmps,x1,x2,x3,x4,x5,rep,req_mhz,stack,cell" > "$LIB"
echo "cellno,rep,req_mhz,cell,when,dev,xmit_pkts,rcv_pkts" > "$WIRE"
echo "cellno,rep,req_mhz,cell,attempt,rc,rows,valid,reason,start_utc,secs,gpu4_mhz,gpu5_mhz" > "$CELLCSV"
{
  echo "stamp=$STAMP host=$(hostname) reps=$REPS freqs=$FREQS gpus=$GPUS nics=$PROCE_NICS iters=$ITERS seed=$SEED"
  echo "git=$(git rev-parse --short HEAD) dirty=$(git status --porcelain | wc -l)"
  echo "driver=$(cat /proc/driver/nvidia/version | head -1)"
  ${CUDA_HOME:-/usr/local/cuda}/bin/nvcc --version | tail -2
  sha256sum "$B"/gin_bench "$B"/ibgda_bench "$B"/ibgda_bench_int "$B"/source/*
  cat "$B"/*.command
  ls -l "$PROCE_LIBS"/nccl/lib "$PROCE_LIBS"/nvshmem/lib/libnvshmem_host.so.3
  ~/tools/libs/bin/pip list 2>/dev/null | grep -i nvidia
  env | grep -E '^(NVSHMEM|NCCL|PROCE|OMPI)_' | sort
} > "$OUT/manifest.txt" 2>&1

lock()   { for g in ${GPUS//,/ }; do sudo -n nvidia-smi -i "$g" -lgc "$1" >/dev/null; done; }
unlock() { for g in ${GPUS//,/ }; do sudo -n nvidia-smi -i "$g" -rgc >/dev/null 2>&1; done
           echo "clocks restored on GPUs $GPUS $(date -u +%T)" >> "$OUT/run.log"; }
trap unlock EXIT
trap 'exit 130' INT TERM

idle() {  # any compute app on our GPUs?
  local uu; uu=$(nvidia-smi --query-gpu=index,uuid --format=csv,noheader | awk -F', ' -v L=",$GPUS," 'index(L, ","$1",") {print $2}')
  ! nvidia-smi --query-compute-apps=gpu_uuid --format=csv,noheader | grep -q -F -f <(echo "$uu")
}
snap() { local k d; for k in 0 1; do d=${NICDEVS[$k]}
  echo "$CELLNO,$r,$F,$name,$1,$d,$(cat /sys/class/infiniband/$d/ports/1/counters/port_xmit_packets),$(cat /sys/class/infiniband/$d/ports/1/counters/port_rcv_packets)" >> "$WIRE"; done; }
mhz() { nvidia-smi -i "$1" --query-gpu=clocks.sm --format=csv,noheader,nounits | tr -d ' '; }

CELLNO=0
echo "start $(date -u +%T)" >> "$OUT/run.log"
for r in $(seq 1 "$REPS"); do
  for F in $(shuf_seeded "$SEED$r" $FREQS); do
    lock "$F"; sleep 2
    echo "rep=$r req=$F gpu4=$(mhz 4) gpu5=$(mhz 5) $(date -u +%T)" >> "$OUT/run.log"
    for i in $(shuf_seeded "$SEED$r$F" $(seq 0 $((${#CELLS[@]} - 1)))); do
      IFS='|' read -r name stack envs re cmd <<< "${CELLS[$i]}"
      CELLNO=$((CELLNO + 1))
      for a in 1 2; do
        w=0; until idle; do sleep 10; w=$((w + 10)); [[ $w -ge 1800 ]] && break; done
        t0=$(date +%s); st=$(date -u +%FT%TZ)
        log="$OUT/raw/c${CELLNO}_r${r}_f${F}_${name}_a$a"
        snap pre
        ( for e in $envs; do export "$e"; done
          env/proce_launch.sh 2 240 $cmd > "$log.out" 2> "$log.err" ); rc=$?
        snap post
        rows=$(grep -cE "$re" "$log.out")
        grep -E "$re" "$log.out" | sed "s/\$/,$r,$F,$stack,$name/" >> "$LIB"
        valid=1 reason=ok
        grep -q "error=800" "$log.err" "$log.out" && { valid=0; reason=error800; }
        grep -qE "mismatched=[1-9]" "$log.err" "$log.out" && { valid=0; reason=validate; }
        [[ $rows -eq 0 ]] && { valid=0; reason="norow_rc$rc"; }
        echo "$CELLNO,$r,$F,$name,$a,$rc,$rows,$valid,$reason,$st,$(( $(date +%s) - t0 )),$(mhz 4),$(mhz 5)" >> "$CELLCSV"
        [[ $rows -gt 0 ]] && break
        sleep 5
      done
    done
  done
done
echo "done $(date -u +%T) cells=$CELLNO" >> "$OUT/run.log"
