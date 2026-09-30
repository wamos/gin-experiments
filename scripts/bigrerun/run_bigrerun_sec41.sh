#!/usr/bin/env bash
# run_bigrerun_sec41.sh -- BIG-RERUN step 2 (2026-09-14): every "cost of one
# operation" measurement on the pinned fast pair kolyoz59 -> kolyoz58,
# one stamp, binaries from ~/bigbin (MD5SUMS), five repeats (latency class).
#
#   1 sec62   run_sec62.sh, all legs: ordering matrix (issue + put+CQE) incl.
#             o5p2d, stages / pointer payload / rtt + G3 anchors, placement
#             (cross-switch, reverse direction), NVSHMEM rc2/rc16 + IBRC
#             unpinned/NUMA0/NUMA1, GDAKI 1-context + GIN Proxy, mini-proxy
#   2 gpumem  NVSHMEM 3.7.2 GPUMEM_ONLY rebuild vs stock, same session
#   3 r1      run_sec43.sh r1: idle rows of every stack incl. tuned mini-proxy
#   4 e8      run_e8.sh x5: inline vs pointer payload sweep (o5p2d)
#   5 sec62b  proxystages + proxygates (CPU-hop stages, +50 us gate)
#   6 sqloc   run_sec62b_extra.sh SQLOC_ONLY: --sq-loc host control
#   7 timer   back-to-back %globaltimer control (Experiments/gb200/timer_control.cu)
#             on both GPUs + SASS of the timer and of the tuned proxy enqueue
#
#   JOBID=<id> [LEGS="sec62 gpumem r1 e8 sec62b sqloc timer"] [WAIT_FIRST=1] scripts/bigrerun/run_bigrerun_sec41.sh
set -uo pipefail
HERE="$(cd "$(dirname "$0")/../.." && pwd)"
export JOBID=${JOBID:?JOBID required}
export PAIR=kolyoz58,kolyoz59 INIT=kolyoz59 NIC=mlx5_0
B=${B:-$HOME/bigbin}
REPS=${REPS:-5}
LEGS=${LEGS:-"sec62 gpumem r1 e8 sec62b sqloc timer"}
STAMP=${STAMP:-$(date -u +%Y%m%dT%H%M%SZ)}
ROOT=${ROOT:-$HERE/results/bigrerun/sec41_$STAMP}; mkdir -p "$ROOT"
export PATH=${CUDA_HOME:-/usr/local/cuda}/bin:$PATH
log() { echo "== $* $(date -u +%H:%M:%S)"; }

# Never share the pair with step 1 (or anything else).
if [[ -n "${WAIT_FIRST:-}" ]]; then
  log "waiting for run_bigrerun_first to exit"
  while pgrep -f 'run_bigrerun_firs[t]' >/dev/null; do sleep 30; done
fi
( cd "$B" && md5sum -c --quiet MD5SUMS ) > "$ROOT/md5check.txt" 2>&1 && log "bigbin md5 ok" || { log "bigbin md5 FAILED"; exit 1; }
{ echo "stamp=$STAMP pair=$PAIR init=$INIT jobid=$JOBID reps=$REPS legs=$LEGS bin=$B"
  echo "git: $(git -C "$HERE" rev-parse --short HEAD) dirty=$(git -C "$HERE" status --porcelain | wc -l)"
  cat "$B/MD5SUMS"; } > "$ROOT/versions.txt"

for leg in $LEGS; do case $leg in
sec62)
  log "sec62"
  OUT="$ROOT/sec62" STAMP=$STAMP REPS=$REPS LEGS="minigda anchors placement nvshmem libs" \
  MGDA=$B/mgda_bench NV=$B/ibgda_bench_372s NVI=$B/ibgda_bench_int372s GIN=$B/gin_bench_231s MPROXY=$B/mproxy_bench \
  FENCE_CELLS="0p0 0p1 1p1 2p1 3p1 4p1 5p1 7p1 8p1 3p3 4p3 5p2 4p2 2p0 5p2d" \
  ANCHORS="5p2d 5p2 2p1 4p3 0p0" RTT_ANCHORS="5p2d 2p1" \
    "$HERE/scripts/oneop/run_sec62.sh" > "$ROOT/sec62.log" 2>&1 ;;
gpumem)
  log "gpumem"
  G="$ROOT/gpumem"; mkdir -p "$G"; CSV="$G/lib.csv"; RAW="$G/raw.log"
  printf '%s\n%s\n' kolyoz59 kolyoz58 > "$G/hostfile"
  echo "mode,host,transport,bytes,ctas,threads,iters,msgs,ms,mmps,gbps,p50_ns,p99_ns,pe,sm_mhz,min_ns,p10_ns,p90_ns,p999_ns,max_ns,mean_ns,p50_first_ns,bg_ctas,bg_mmps,rep,build,cfg" > "$CSV"
  for r in $(seq 1 "$REPS"); do
    for V in "gpumem:env/nvshmem372g_env.sh:$B/ibgda_bench_372g" "stock:env/nvshmem372_env.sh:$B/ibgda_bench_372s"; do
      IFS=: read -r tag envf bin <<< "$V"
      for M in "wqecost --inflight 1" p_lat put_lat rtt; do
        for a in 1 2; do
          before=$(wc -l < "$CSV")
          echo "### rep=$r $tag $M attempt=$a" >> "$RAW"
          ( source "$HERE/$envf"; export NVSHMEM_HCA_LIST=$NIC:1 NVSHMEM_IBGDA_NUM_RC_PER_PE=2 NVSHMEM_IB_ENABLE_IBGDA=1 SLURM_HOSTFILE="$G/hostfile"
            timeout 300 srun --jobid=$JOBID --mpi=pmix -m arbitrary -N2 -n2 --ntasks-per-node=1 --gpus-per-task=1 --overlap --export=ALL \
              "$bin" --mode $M --bytes 8 --iters 5000 --boost-ms 200 </dev/null 2>>"$RAW" ) \
            | grep -E '^(wqecost|p_lat|put_lat|rtt)' | sed "s/\$/,$r,$tag,rc2/" >> "$CSV"
          [[ $(wc -l < "$CSV") -gt $before ]] && break
          echo "### EMPTY" >> "$RAW"; sleep 5
        done
      done
    done
  done ;;
r1)
  log "sec43 r1"
  OUT="$ROOT/r1" STAMP=$STAMP BIN=$B LEGS=r1 REPS=$REPS MGDA=$B/mgda_bench_o5p2d MTAG=o5p2d STALL_S=90 \
    "$HERE/scripts/proxies/run_sec43.sh" > "$ROOT/r1.log" 2>&1 ;;
e8)
  log "e8"
  for r in $(seq 1 "$REPS"); do
    s="${STAMP}_bigrerun_r$r"; echo "$s" >> "$ROOT/e8_stamps.txt"
    STAMP=$s MGDA=$B/mgda_bench_o5p2d NODES=$PAIR "$HERE/scripts/oneop/run_e8.sh" > "$ROOT/e8_r$r.log" 2>&1
  done ;;
sec62b)
  log "sec62b stages+gates"
  OUT="$ROOT/sec62b" STAMP=$STAMP REPS=$REPS LEGS="proxystages proxygates" \
  MPROXY=$B/mproxy_bench MPROXY_REF=$B/mproxy_bench_ref MGDA=$B/mgda_bench NV=$B/ibgda_bench_372s GIN=$B/gin_bench_231s \
    "$HERE/scripts/oneop/run_sec62b.sh" > "$ROOT/sec62b.log" 2>&1 ;;
sqloc)
  log "sqloc"
  OUT="$ROOT/sec62b" STAMP=$STAMP REPS=$REPS SQLOC_ONLY=1 MPROXY=$B/mproxy_bench MGDA=$B/mgda_bench \
    "$HERE/scripts/oneop/run_sec62b_extra.sh" > "$ROOT/sqloc.log" 2>&1 ;;
timer)
  log "timer control"
  T="$ROOT/timer"; mkdir -p "$T"
  cp "$HERE/Experiments/timer_control_pib.sass" "$T/"
  cuobjdump --dump-sass "$B/mproxy_bench" > "$T/mproxy_bench.sass" 2>"$T/mproxy_bench.sass.err"
  for h in kolyoz59 kolyoz58; do for r in $(seq 1 "$REPS"); do
    timeout 300 srun --jobid=$JOBID -w $h -N1 -n1 --gpus-per-task=1 --overlap --export=ALL \
      "$B/timer_control_pib" --iters 10000 --warmup 1000 --dump "$T/timer_${h}_r$r.csv" </dev/null > "$T/timer_${h}_r$r.out" 2>&1
    echo "$h r$r rc=$?" >> "$T/rc.txt"
  done; done ;;
esac; done
log "sec41 ALL DONE -> $ROOT"
