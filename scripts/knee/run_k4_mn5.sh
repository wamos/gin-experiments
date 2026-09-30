#!/usr/bin/env bash
# K4 on MareNostrum 5: fan-out / fan-in at a fixed
# sender-side active set. NPES PEs on NPES nodes (one GPU + one NIC each), the
# K1 activeqp kernel (warp-coalesced posting, fixed 16x256 grid) with its A
# active QPs spread over K ring-successor peers (A/K QPs per peer, pool
# POOL per peer). Arms: uni = PE0 drives, its K receivers are idle (sender
# active count A, each receiver serves A/K QPs from one sender); all = every
# PE drives its own ring (each receiver also serves K senders x A/K QPs = A
# responder-side QPs, and sends at the same time). Derived from run_k1_mn5.sh.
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
STAMP=${STAMP:-$(date -u +%Y%m%dT%H%M%SZ)}${HANDLER:+}
BIN=${BIN:-$HERE/Experiments/ibgda_bench_mn5k}
OLDBIN=${OLDBIN:-$HERE/Experiments/ibgda_bench_mn5b}
DEV=${DEV:-mlx5_0}
POOL=${POOL:-1024}          # RC QPs per peer; allocated per PE = POOL x NPES
SCHED=${SCHED:-"preflight uni all half thread"}
# (A,K) cells: A active QPs on the driver spread over K peers, A/K <= POOL
CELLS=${CELLS:-"1024:1 1024:2 1024:4 2048:2 2048:4 3584:7 4096:4 7168:7"}
ITERS=${ITERS:-8000}
CTAS=${CTAS:-16}
THREADS=${THREADS:-256}
REPS=${REPS:-2}
WARP=${WARP:-1}
HANDLER=${HANDLER:-cpu}       # NVSHMEM_IBGDA_NIC_HANDLER: cpu (gdrcopy) | cpu_host_memory (second host backend)
export NVSHMEM_IBGDA_NIC_HANDLER=$HANDLER          # --qp-warp: 1 = warp-coalesced posting (stock mechanics), 0 = per-thread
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
NPES=${NPES:-8}
SRUN="srun --mpi=pmi2 -N$NPES -n$NPES --ntasks-per-node=1 --gpus-per-task=1 --overlap --export=ALL"
H=( $(scontrol show hostnames "$SLURM_JOB_NODELIST") )
[[ ${#H[@]} -ge $NPES ]] || { echo "need $NPES nodes" >&2; exit 2; }

HDR="mode,host,transport,bytes,ctas,threads,iters,msgs,ms,mmps,gbps,p50_ns,p99_ns,pe,\
sm_mhz,min_ns,p10_ns,p90_ns,p999_ns,max_ns,mean_ns,p50_first_ns,bg_ctas,bg_mmps,\
bg_win_mmps,bg_peer_win_mmps,producers_per_queue,queues,queue_slots"
EXTRA="tag,arm,pool,active,peers,drivers,burst,warp,ctas_cfg,threads_cfg,qp_depth,rep,handler,post_ms,drain_ms,\
qpact_touched,qpact_idle_touched,qpact_min,qpact_max,qpact_sum,qpact_expect,validate_bad,rcode,cell_s,xmit_bpm,err_delta"

OUT="$HERE/results/knee_review/$STAMP"; mkdir -p "$OUT"
CSV="$OUT/k4_rate.csv"; echo "$HDR,$EXTRA" > "$CSV"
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

# run_cell <tag> <arm> <bin> <pool> <active> <peers> <drivers> <burst> <warp> <ctas> <threads> <rep> <bench args...>
run_cell() {
  local tag=$1 arm=$2 bin=$3 pool=$4 active=$5 peers=$6 drivers=$7 burst=$8 warp=$9 ctas=${10} threads=${11} rep=${12}; shift 12
  local raw="$OUT/raw_${tag}.log"
  local depth=${NVSHMEM_QP_DEPTH:-1024}
  echo "-- $tag (arm=$arm pool=$pool active=$active peers=$peers drivers=$drivers burst=$burst warp=$warp grid=${ctas}x${threads} rep=$rep) $(date -u +%H:%M:%S)" >&2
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
  local rows; rows=$(grep -hE "^(msgrate|activeqp)," "$raw")
  local row; row=$(echo "$rows" | awk -F, '$14==0' | head -1); [[ -z $row ]] && row=$(echo "$rows" | head -1)
  local msgs; msgs=$(echo "$rows" | awk -F, '$2=="'"${H[0]}"'"{s+=$8} END{print s+0}')
  local d; d=$(ctr_delta "$tag"); local xb=${d% *} ed=${d#* }
  local bpm=na; [[ $xb != na && -n $msgs && $msgs -gt 0 ]] 2>/dev/null && bpm=$(awk -v x="$xb" -v m="$msgs" 'BEGIN{printf "%.1f", x/m}')
  if [[ -n $rows ]]; then
    echo "$rows" | sed "s/\$/,$tag,$arm,$pool,$active,$peers,$drivers,$burst,$warp,$ctas,$threads,$depth,$rep,${hline:-none},${f[0]:-na},${f[1]:-na},${f[2]:-na},${f[3]:-na},${f[4]:-na},${f[5]:-na},${f[6]:-na},${f[7]:-na},${val:-na},$rcode,$cell_s,$bpm,$ed/" >> "$CSV"
  fi
  local mmps
  mmps=$(echo "$rows" | awk -F, -v p0="$(echo "$row" | awk -F, '{print $10+0}')" '{v[NR]=$10; s+=$10} END{n=asort(v); if(n) printf "pe0=%.1f min=%.1f med=%.1f max=%.1f sum=%.1f n=%d", p0, v[1], v[int((n+1)/2)], v[n], s, n}')
  echo "   ${mmps:-none} handler=${hline:-none} post_ms=${f[0]:-na} drain_ms=${f[1]:-na} touched=${f[2]:-na}/${active} idle_touched=${f[3]:-na} min/max=${f[4]:-na}/${f[5]:-na} sum/expect=${f[6]:-na}/${f[7]:-na} validate_bad=${val:-na} rc=$rcode ${cell_s}s wire=${bpm}B/msg err=$ed" >&2
  [[ $rcode -ne 0 ]] && echo "   !! rc=$rcode for $tag" >&2
  grep -E "ERROR|error|WARN" "$raw" | grep -v "cudaHostRegister\|CPU fallback" | head -3 >&2
  gzip -f "$raw"
  return 0
}
# aq_cell <tag> <arm> <active> <peers> <drivers> <rep> [warp]
aq_cell() {
  local w=${7:-$WARP}
  run_cell "$1" "$2" "$BIN" "$POOL" "$3" "$4" "$5" 1 "$w" "$CTAS" "$THREADS" "$6" \
    --mode activeqp --bytes 8 --iters "$ITERS" --active-qps "$3" --active-peers "$4" --aq-drivers "$5" \
    --qp-burst 1 --qp-warp "$w" --boost-ms 200
}
# stock_cell <tag> <arm> <bin> <rc> <ctas> <rep>: stage-1 style msgrate, even ranks -> ring successor
stock_cell() {
  run_cell "$1" "$2" "$3" "$4" "$4" 1 -1 0 0 "$5" 256 "$6" \
    --mode msgrate --bytes 8 --iters 4000 --boost-ms 200
}
# min over the driver rows of a tag (old-binary rows have 24 base columns, new ones 29)
# tag is the first appended column: NF-25 (26 appended columns; base rows have 24 or 29 fields)
min_of() { awk -F, -v t="$1" '{tag=$(NF-25)} tag==t{if(m==""||$10+0<m+0)m=$10} END{if(m!="") printf "%.1f", m; else print "na"}' "$CSV"; }

for S in $SCHED; do
case "$S" in
preflight)
  echo "===== preflight: node test  $(date -u)" >&2
  for t in lat bw; do
    local_args="-d $DEV -F"
    [[ $t == lat ]] && local_args="$local_args -s 8 -n 5000" || local_args="$local_args -s 65536 -n 2000 --report_gbits"
    timeout 150 srun --overlap -w "${H[1]}" -N1 -n1 ib_write_$t $local_args -p 18515 > "$OUT/perftest_${t}_server.log" 2>&1 &
    sleep 3
    timeout 120 srun --overlap -w "${H[0]}" -N1 -n1 ib_write_$t $local_args -p 18515 "${H[1]}" > "$OUT/perftest_${t}_client.log" 2>&1
    wait
    echo "   ib_write_$t: $(grep -E '^ +(8|65536) ' "$OUT/perftest_${t}_client.log" | head -1)" >&2
  done
  # stage-1 anchor on every even->odd pair at once (4 pairs on 8 nodes), min over pairs must hold
  stock_cell pf_old_rc16   pf_anchor "$OLDBIN" 16 16 0
  stock_cell pf_old_rc16b  pf_anchor "$OLDBIN" 16 16 1
  stock_cell pf_new_rc16   pf_anchor "$BIN"    16 16 0
  a16=$(min_of pf_old_rc16); a16b=$(min_of pf_old_rc16b); n16=$(min_of pf_new_rc16)
  errs=$(awk -F, '$(NF-24)=="pf_anchor"{e+=$NF} END{print e+0}' "$CSV")
  echo "   preflight: min over pairs rc16=$a16 / $a16b (ref $PF_REF) newbin=$n16 err_delta_sum=$errs" >&2
  ok=$(awk -v a="$a16" -v b="$a16b" -v r="$PF_REF" -v m="$PF_MIN" -v e="$errs" 'BEGIN{print (a+0>=r*m && b+0>=r*m && e==0) ? 1 : 0}')
  if [[ $ok != 1 ]]; then
    echo "!! PREFLIGHT FAILED (a pair below ${PF_MIN}x${PF_REF} or error counters moved); see the raw rows for the slow host" >&2
    [[ ${PREFLIGHT_ABORT:-1} -eq 1 ]] && { echo "!! aborting (PREFLIGHT_ABORT=0 to continue anyway)" >&2; exit 3; }
  else
    echo "   PREFLIGHT OK" >&2
  fi ;;
uni)
  for REP in $(seq 1 "$REPS"); do
    echo "===== uni (PE0 drives, receivers idle) pass $REP  $(date -u)" >&2
    for C in $CELLS; do A=${C%:*}; K=${C#*:}; aq_cell "un_a${A}_k${K}_p${REP}" uni "$A" "$K" 1 "$REP"; done
  done ;;
all)
  for REP in $(seq 1 "$REPS"); do
    echo "===== all (every PE drives its ring) pass $REP  $(date -u)" >&2
    for C in $CELLS; do A=${C%:*}; K=${C#*:}; aq_cell "al_a${A}_k${K}_p${REP}" all "$A" "$K" 0 "$REP"; done
  done ;;
half)
  # receiver-heavy / send-light: PEs 0..D-1 drive K ring successors. With
  # D=4, K=4 on 8 PEs: PE0 sends only (its receivers 1-4 are busy), PEs 1-3
  # send and serve 1-3 senders, PEs 4-7 serve 4-1 senders and send nothing.
  # Per-PE rows separate "sends while serving" from "sends to busy receivers".
  for REP in $(seq 1 "$REPS"); do
    echo "===== half (drivers=${HALF_D:-4}) pass $REP  $(date -u)" >&2
    for C in ${HALF_CELLS:-1024:4 2048:4 4096:4}; do A=${C%:*}; K=${C#*:}; aq_cell "hf_a${A}_k${K}_p${REP}" half "$A" "$K" "${HALF_D:-4}" "$REP"; done
  done ;;
bidir)
  # small-set bidirectional control: every PE sends and serves a working set
  # far below any knee, so the "all" arm's 0.85 at 1,024 can be read against
  # the plain cost of two-way traffic on one NIC.
  for REP in $(seq 1 "$REPS"); do
    echo "===== bidir small-set control pass $REP  $(date -u)" >&2
    for C in ${BIDIR_CELLS:-64:1 64:4 256:1 256:4 512:4}; do A=${C%:*}; K=${C#*:}; aq_cell "bd_a${A}_k${K}_p${REP}" all "$A" "$K" 0 "$REP"; done
    for C in ${BIDIR_CELLS:-64:1 64:4 256:1 256:4 512:4}; do A=${C%:*}; K=${C#*:}; aq_cell "bu_a${A}_k${K}_p${REP}" uni "$A" "$K" 1 "$REP"; done
  done ;;
thread)
  echo "===== per-thread contrast (warp=0)  $(date -u)" >&2
  for C in ${THREAD_CELLS:-4096:4 1024:1}; do A=${C%:*}; K=${C#*:}
    aq_cell "th_un_a${A}_k${K}_p1" uni_thread "$A" "$K" 1 1 0
    aq_cell "th_al_a${A}_k${K}_p1" all_thread "$A" "$K" 0 1 0
  done ;;
*) echo "!! unknown sched $S" >&2 ;;
esac
done
echo "===== k4 done -> $OUT  $(date -u)" >&2
