#!/usr/bin/env bash
# K1 on MareNostrum 5: active-QP sweep at fixed
# resources. Two PEs, one GPU + one NIC per node, unidirectional RC traffic
# PE0 -> PE1, NVSHMEM 3.4.5 with the CPU-assisted handler (the only IBGDA
# handler this platform allows). Binary: Experiments/ibgda_bench_mn5k =
# ibgda_bench.cu -DBENCH_INTERNAL (mode activeqp, see the kernel comment).
#
# Node test first: a host-verbs perftest pair
# (ib_write_lat / ib_write_bw on the same NIC pair), then the stage-1 anchor
# cells with the stage-1 style binary -- RC=16 x 16 CTAs x 256 threads 8 B
# (stage 1: 257.4 M msg/s, spread <= 0.3 %) and RC=256 x 256 CTAs
# (234.2). Port-counter deltas around every cell (bytes on the wire per
# message, error counters). PREFLIGHT gate: anchor >= PF_MIN of 257.4 and
# zero error-counter deltas, else exit 3 (PREFLIGHT_ABORT=0 to continue).
#
# Schedules (SCHED, space-separated, in order):
#   preflight  perftest + anchors + new-binary msgrate twin
#   pilot      submitter grid at A=256 and A=POOL (ctas 1..16 x 256 threads)
#   sweep      A in AS, pool POOL, burst 1, grid CTAS x 256, REPS passes
#   burst      B in {16,256} at A in BURST_AS
#   idle       allocated-but-idle: pool in IDLE_POOLS at A=IDLE_A
#   grid       second fixed grid (GRID2 CTAs) over GRID_AS
#   dur        run length 1/4 x ITERS at A in DUR_AS
# Usage (inside an sbatch/salloc with 2 nodes):  [STAMP=..] scripts/knee/run_k1_mn5.sh
set -uo pipefail
HERE="$(cd "$(dirname "$0")/../.." && pwd)"
NVENV=${NVENV:-env/nvshmem345_mn5.sh}
source "$HERE/$NVENV"
export NVSHMEM_DISABLE_P2P=1
STAMP=${STAMP:-$(date -u +%Y%m%dT%H%M%SZ)}
BIN=${BIN:-$HERE/Experiments/ibgda_bench_mn5k}
OLDBIN=${OLDBIN:-$HERE/Experiments/ibgda_bench_mn5b}
DEV=${DEV:-mlx5_0}
POOL=${POOL:-4096}
SCHED=${SCHED:-"preflight pilot sweep burst idle grid dur"}
ITERS=${ITERS:-8000}
CTAS=${CTAS:-16}
THREADS=${THREADS:-256}
REPS=${REPS:-3}
WARP=${WARP:-0}          # --qp-warp: 1 = warp-coalesced posting (stock mechanics), 0 = per-thread
THREAD_AS=${THREAD_AS:-"1024 2048 4096"}   # per-thread contrast cells when WARP=1
AS=${AS:-"16 64 256 512 1024 1280 1408 1536 2048 3072 4096"}
BURST_AS=${BURST_AS:-"256 1024 2048 4096"}
IDLE_POOLS=${IDLE_POOLS:-"256 1024"}
IDLE_A=${IDLE_A:-256}
GRID2=${GRID2:-4}
GRID_AS=${GRID_AS:-"256 1024 2048 4096"}
DUR_AS=${DUR_AS:-"256 4096"}
PF_REF=${PF_REF:-257.4}
PF_MIN=${PF_MIN:-0.90}
SRUN="srun --mpi=pmi2 -N2 -n2 --ntasks-per-node=1 --gpus-per-task=1 --overlap --export=ALL"
H=( $(scontrol show hostnames "$SLURM_JOB_NODELIST") )
[[ ${#H[@]} -ge 2 ]] || { echo "need 2 nodes" >&2; exit 2; }

HDR="mode,host,transport,bytes,ctas,threads,iters,msgs,ms,mmps,gbps,p50_ns,p99_ns,pe,\
sm_mhz,min_ns,p10_ns,p90_ns,p999_ns,max_ns,mean_ns,p50_first_ns,bg_ctas,bg_mmps,\
bg_win_mmps,bg_peer_win_mmps,producers_per_queue,queues,queue_slots"
EXTRA="tag,arm,pool,active,burst,warp,ctas_cfg,threads_cfg,qp_depth,rep,handler,post_ms,drain_ms,\
qpact_touched,qpact_idle_touched,qpact_min,qpact_max,qpact_sum,qpact_expect,validate_bad,rcode,cell_s,xmit_bpm,err_delta"

OUT="$HERE/results/knee_review/$STAMP"; mkdir -p "$OUT"
CSV="$OUT/k1_rate.csv"; echo "$HDR,$EXTRA" > "$CSV"
{ echo "== $(date -u) STAMP=$STAMP JOB=${SLURM_JOB_ID:-} NODES=$SLURM_JOB_NODELIST sender=${H[0]} target=${H[1]}"
  echo "== sched=[$SCHED] pool=$POOL iters=$ITERS ctas=$CTAS threads=$THREADS reps=$REPS AS=[$AS]"
  echo "== bin=$BIN oldbin=$OLDBIN nvenv=$NVENV dev=$DEV"
  md5sum "$BIN" "$OLDBIN" "$HERE/Experiments/ibgda_bench.cu"
  echo "NVSHMEM: $(strings $NVSHMEM_HOME/lib/libnvshmem_host.so | grep -m1 -E '^3\.[0-9]+\.[0-9]+')"
  for h in "${H[@]}"; do
    echo "--- $h"
    srun --overlap -w "$h" -N1 -n1 bash -c "nvidia-smi --query-gpu=name,driver_version,clocks.max.sm --format=csv,noheader | head -1; \
      ibv_devinfo -d $DEV | grep -E 'fw_ver|board_id|state|active_mtu|link_layer'; \
      cat /sys/class/infiniband/$DEV/device/numa_node; nvidia-smi topo -m 2>/dev/null | head -12; \
      lscpu | grep -E 'Model name|NUMA node\(s\)'" 2>&1
  done
} > "$OUT/versions.txt" 2>&1
env | sort > "$OUT/env.txt"

CTRS=(out_of_buffer local_ack_timeout_err packet_seq_err req_cqe_error duplicate_request rnr_nak_retry_err)
snap() {  # snap <tag> -- hw_counters + port_xmit_data on both nodes
  for h in "${H[@]}"; do
    srun --overlap -w "$h" -N1 -n1 bash -c "
      { for c in ${CTRS[*]}; do
          echo -n \"\$c=\$(cat /sys/class/infiniband/$DEV/ports/1/hw_counters/\$c 2>/dev/null) \"
        done
        echo \"port_xmit_data=\$(cat /sys/class/infiniband/$DEV/ports/1/counters/port_xmit_data 2>/dev/null)\"
      }" > "$OUT/ctr_${h}_$1.txt" 2>/dev/null || true
  done
}
# ctr_delta <tag> -> "xmit_bytes err_delta" for the sender host
ctr_delta() {
  local pre="$OUT/ctr_${H[0]}_$1_pre.txt" post="$OUT/ctr_${H[0]}_$1_post.txt"
  [[ -s $pre && -s $post ]] || { echo "na na"; return; }
  local xa xb; xa=$(grep -oE "port_xmit_data=[0-9]+" "$pre" | cut -d= -f2); xb=$(grep -oE "port_xmit_data=[0-9]+" "$post" | cut -d= -f2)
  local err=0
  for c in "${CTRS[@]}"; do
    local a b; a=$(grep -oE "$c=[0-9]+" "$pre" | cut -d= -f2); b=$(grep -oE "$c=[0-9]+" "$post" | cut -d= -f2)
    [[ -n $a && -n $b ]] && err=$(( err + b - a ))
  done
  # port_xmit_data counts 32-bit words
  echo "$(( (xb - xa) * 4 )) $err"
}

# run_cell <tag> <arm> <bin> <pool> <active> <burst> <warp> <ctas> <threads> <rep> <bench args...>
run_cell() {
  local tag=$1 arm=$2 bin=$3 pool=$4 active=$5 burst=$6 warp=$7 ctas=$8 threads=$9 rep=${10}; shift 10
  local raw="$OUT/raw_${tag}.log"
  local depth=${NVSHMEM_QP_DEPTH:-1024}
  echo "-- $tag (arm=$arm pool=$pool active=$active burst=$burst warp=$warp grid=${ctas}x${threads} rep=$rep) $(date -u +%H:%M:%S)" >&2
  snap "${tag}_pre"
  local t0=$SECONDS
  ( export NVSHMEM_IBGDA_NUM_RC_PER_PE=$pool NVSHMEM_IBGDA_RC_MAP_BY=cta
    timeout ${CELL_TIMEOUT:-600} $SRUN "$bin" "$@" --ctas "$ctas" --threads "$threads" ) > "$raw" 2>&1
  local rcode=$?
  local cell_s=$(( SECONDS - t0 ))
  snap "${tag}_post"
  local hline; hline=$(grep -m1 -oE "NIC handler will be [A-Za-z_ ]+ backend" "$raw" \
                       | sed 's/NIC handler will be //; s/ backend//; s/ /_/g')
  local val; val=$(grep -hoE "mismatched=[0-9]+" "$raw" | grep -oE "[0-9]+" | sort -rn | head -1)
  local aq; aq=$(grep -m1 "ACTIVEQP pool=" "$raw")
  local f=(); local k
  for k in post_ms drain_ms qpact_touched qpact_idle_touched qpact_min qpact_max qpact_sum qpact_expect; do
    f+=("$(echo "$aq" | grep -oE "$k=[0-9.]+" | cut -d= -f2)")
  done
  local row; row=$(grep -hE "^(msgrate|activeqp)," "$raw" | head -1)
  local msgs; msgs=$(echo "$row" | awk -F, '{print $8}')
  local d; d=$(ctr_delta "$tag"); local xb=${d% *} ed=${d#* }
  local bpm=na; [[ $xb != na && -n $msgs && $msgs -gt 0 ]] 2>/dev/null && bpm=$(awk -v x="$xb" -v m="$msgs" 'BEGIN{printf "%.1f", x/m}')
  if [[ -n $row ]]; then
    echo "$row,$tag,$arm,$pool,$active,$burst,$warp,$ctas,$threads,$depth,$rep,${hline:-none},${f[0]:-na},${f[1]:-na},${f[2]:-na},${f[3]:-na},${f[4]:-na},${f[5]:-na},${f[6]:-na},${f[7]:-na},${val:-na},$rcode,$cell_s,$bpm,$ed" >> "$CSV"
  fi
  local mmps; mmps=$(echo "$row" | awk -F, '{print $10}')
  echo "   mmps=${mmps:-none} handler=${hline:-none} post_ms=${f[0]:-na} drain_ms=${f[1]:-na} touched=${f[2]:-na}/${active} idle_touched=${f[3]:-na} min/max=${f[4]:-na}/${f[5]:-na} sum/expect=${f[6]:-na}/${f[7]:-na} validate_bad=${val:-na} rc=$rcode ${cell_s}s wire=${bpm}B/msg err=$ed" >&2
  [[ $rcode -ne 0 ]] && echo "   !! rc=$rcode for $tag" >&2
  grep -E "ERROR|error|WARN" "$raw" | grep -v "cudaHostRegister\|CPU fallback" | head -3 >&2
  gzip -f "$raw"
  return 0
}
# aq_cell <tag> <arm> <pool> <active> <burst> <ctas> <rep> [iters] [warp]
aq_cell() {
  local it=${8:-$ITERS} w=${9:-$WARP}
  run_cell "$1" "$2" "$BIN" "$3" "$4" "$5" "$w" "$6" "$THREADS" "$7" \
    --mode activeqp --bytes 8 --iters "$it" --active-qps "$4" --qp-burst "$5" --qp-warp "$w" --boost-ms 200
}
# stock_cell <tag> <arm> <bin> <rc> <ctas> <rep>: stage-1 style msgrate, fixed peer
stock_cell() {
  run_cell "$1" "$2" "$3" "$4" "$4" 0 0 "$5" 256 "$6" \
    --mode msgrate --bytes 8 --iters 4000 --boost-ms 200
}
mean_of() { awk -F, -v t="$1" '$30==t{s+=$10;n++} END{if(n) printf "%.1f", s/n; else print "na"}' "$CSV"; }

for S in $SCHED; do
case "$S" in
preflight)
  echo "===== preflight: node test  $(date -u)" >&2
  # 1. host verbs on the same NIC pair: latency and bandwidth (perftest)
  for t in lat bw; do
    local_args="-d $DEV -F"
    [[ $t == lat ]] && local_args="$local_args -s 8 -n 5000" || local_args="$local_args -s 65536 -n 2000 --report_gbits"
    timeout 150 srun --overlap -w "${H[1]}" -N1 -n1 ib_write_$t $local_args -p 18515 > "$OUT/perftest_${t}_server.log" 2>&1 &
    sleep 3
    timeout 120 srun --overlap -w "${H[0]}" -N1 -n1 ib_write_$t $local_args -p 18515 "${H[1]}" > "$OUT/perftest_${t}_client.log" 2>&1
    wait
    echo "   ib_write_$t: $(grep -E '^ +(8|65536) ' "$OUT/perftest_${t}_client.log" | head -1)" >&2
  done
  # 2. stage-1 anchors with the stage-1-style binary, then the new binary's msgrate twin
  stock_cell pf_old_rc16   pf_anchor "$OLDBIN" 16  16  0
  stock_cell pf_old_rc256  pf_anchor "$OLDBIN" 256 256 0
  stock_cell pf_new_rc16   pf_anchor "$BIN"    16  16  0
  stock_cell pf_old_rc16b  pf_anchor "$OLDBIN" 16  16  1
  a16=$(mean_of pf_old_rc16); a16b=$(mean_of pf_old_rc16b); a256=$(mean_of pf_old_rc256); n16=$(mean_of pf_new_rc16)
  errs=$(awk -F, '$31=="pf_anchor"{e+=$NF} END{print e+0}' "$CSV")
  echo "   preflight: rc16=$a16 / $a16b (ref $PF_REF) rc256=$a256 (ref 234.2) newbin_rc16=$n16 err_delta_sum=$errs" >&2
  ok=$(awk -v a="$a16" -v b="$a16b" -v r="$PF_REF" -v m="$PF_MIN" -v e="$errs" 'BEGIN{print (a>=r*m && b>=r*m && e==0) ? 1 : 0}')
  if [[ $ok != 1 ]]; then
    echo "!! PREFLIGHT FAILED (anchor below ${PF_MIN}x${PF_REF} or error counters moved) on ${H[0]}->${H[1]}" >&2
    [[ ${PREFLIGHT_ABORT:-1} -eq 1 ]] && { echo "!! aborting (PREFLIGHT_ABORT=0 to continue anyway)" >&2; exit 3; }
  else
    echo "   PREFLIGHT OK" >&2
  fi ;;
pilot)
  echo "===== pilot: submitter grid  $(date -u)" >&2
  for C in 1 2 4 8 16; do aq_cell "pl_a256_c${C}_p1"   pilot "$POOL" 256     1 "$C" 1; done
  for C in 4 16;       do aq_cell "pl_a${POOL}_c${C}_p1" pilot "$POOL" "$POOL" 1 "$C" 1; done ;;
sweep)
  for REP in $(seq 1 "$REPS"); do
    echo "===== sweep pass $REP  $(date -u)" >&2
    for A in $AS; do aq_cell "sw_a${A}_p${REP}" sweep "$POOL" "$A" 1 "$CTAS" "$REP"; done
  done ;;
burst)
  echo "===== burst  $(date -u)" >&2
  for B in 16 256; do for A in $BURST_AS; do aq_cell "bu_a${A}_b${B}_p1" burst "$POOL" "$A" "$B" "$CTAS" 1; done; done ;;
idle)
  echo "===== allocated-but-idle  $(date -u)" >&2
  for P in $IDLE_POOLS; do for REP in 1 2; do aq_cell "id_pool${P}_a${IDLE_A}_p${REP}" idle "$P" "$IDLE_A" 1 "$CTAS" "$REP"; done; done ;;
grid)
  echo "===== second grid ($GRID2 CTAs)  $(date -u)" >&2
  for A in $GRID_AS; do aq_cell "gr_c${GRID2}_a${A}_p1" grid "$POOL" "$A" 1 "$GRID2" 1; done ;;
thread)
  echo "===== per-thread contrast (warp=0)  $(date -u)" >&2
  for A in $THREAD_AS; do for REP in 1 2; do aq_cell "th_a${A}_p${REP}" thread "$POOL" "$A" 1 "$CTAS" "$REP" "$ITERS" 0; done; done ;;
dur)
  echo "===== duration  $(date -u)" >&2
  for A in $DUR_AS; do
    aq_cell "du_a${A}_i$((ITERS/4))_p1" dur "$POOL" "$A" 1 "$CTAS" 1 $((ITERS/4))
    aq_cell "du_a${A}_i$((ITERS*4))_p1" dur "$POOL" "$A" 1 "$CTAS" 1 $((ITERS*4))
  done ;;
*) echo "!! unknown sched $S" >&2 ;;
esac
done
echo "===== k1 done -> $OUT  $(date -u)" >&2
