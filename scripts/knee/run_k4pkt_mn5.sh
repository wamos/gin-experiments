#!/usr/bin/env bash
# K4 packet/payload run on MareNostrum 5: packet counters and payload size at
# the "sends and serves" knee. Copy of run_k4_mn5.sh (kept untouched as the
# provenance of k4_45816003 / k4_45818045) with:
#   a. every port counter and hw_counter snapshotted on every node per cell
#      (ctr_<host>_<tag>_{pre,post}.txt, one name=value per line);
#   b. per-row deltas of the row's own host appended (xmit/rcv bytes and
#      packets, port_xmit_wait, rx_write_requests, error sum); hosts.txt maps
#      PE -> host so analyze_k4pkt.py can read every node's counters, drivers
#      and receive-only NICs alike;
#   c. --bytes per cell with an iteration count per size (pay schedule);
#   d. a burst schedule (--qp-burst 16/256 in the all arm) and a target
#      schedule (--aq-target: drivers all send to one receive-only PE);
#   e. a perftest -q sweep (pfq), uni and bidirectional, on one node pair.
# Binary: ibgda_bench_mn5k4c (ibgda_bench.cu with --aq-target, -DBENCH_INTERNAL).
#
# Schedules (SCHED, space-separated, in order):
#   preflight  perftest pair + stage-1 anchors on the four even->odd pairs
#   pfq        ib_write_bw -s 8 -q N, uni and -b, N in PFQ_QPS, counters around
#   pkt        8 B, PKT_CELLS, uni and all, PKT_REPS passes
#   half       drivers=4 at HALF_CELLS, one pass (send-only / receive-only contrast)
#   pay        PAY_BYTES x PAY_CELLS, uni and all, PAY_REPS passes
#   burst      --qp-burst in BURST_B at BURST_CELLS, all (+ one uni control), BURST_REPS
#   target     --aq-target TARGET_R, drivers in TARGET_D, TARGET_A QPs each, TARGET_REPS
# Usage (inside an sbatch/salloc with 8 nodes):  [STAMP=..] scripts/knee/run_k4pkt_mn5.sh
set -uo pipefail
HERE="$(cd "$(dirname "$0")/../.." && pwd)"
NVENV=${NVENV:-env/nvshmem345_mn5.sh}
source "$HERE/$NVENV"
export NVSHMEM_DISABLE_P2P=1
STAMP=${STAMP:-$(date -u +%Y%m%dT%H%M%SZ)}
BIN=${BIN:-$HERE/Experiments/ibgda_bench_mn5k4c}
OLDBIN=${OLDBIN:-$HERE/Experiments/ibgda_bench_mn5b}
DEV=${DEV:-mlx5_0}
POOL=${POOL:-1024}          # RC QPs per peer; allocated per PE = POOL x NPES
SCHED=${SCHED:-"preflight pfq pkt half pay burst target"}
# (A,K) cells: A active QPs on the driver spread over K peers, A/K <= POOL.
# 1,280 / 1,792 / 2,560 bracket the onset; W+1 = 129 and T+1 = 4,097 are
# coprime with each (the visit stride must not pin a warp to one peer).
PKT_CELLS=${PKT_CELLS:-"1024:1 1024:2 1024:4 1280:4 1792:4 2048:2 2048:4 2560:4 4096:4 3584:7 7168:7"}
PKT_REPS=${PKT_REPS:-3}
HALF_CELLS=${HALF_CELLS:-"1024:4 4096:4"}
HALF_D=${HALF_D:-4}
PAY_BYTES=${PAY_BYTES:-"64 128 256 512 1024 7168"}   # 8 B comes from pkt
PAY_CELLS=${PAY_CELLS:-"1024:4 2048:4 4096:4"}
PAY_REPS=${PAY_REPS:-2}
BURST_B=${BURST_B:-"16 256"}
BURST_CELLS=${BURST_CELLS:-"1024:4 2048:4 4096:4"}
BURST_REPS=${BURST_REPS:-2}
TARGET_D=${TARGET_D:-"1 2 4 7"}
TARGET_R=${TARGET_R:-7}
TARGET_A=${TARGET_A:-1024}
TARGET_REPS=${TARGET_REPS:-2}
PFQ_QPS=${PFQ_QPS:-"64 1024 2048 4096"}
PFQ_ARGS=${PFQ_ARGS:-"-s 8 -D 4 -F --report_gbits"}
ITERS=${ITERS:-8000}
declare -A ITERS_BY_SIZE=( [8]=$ITERS [64]=8000 [128]=8000 [256]=4000 [512]=4000 [1024]=2000 [4096]=800 [7168]=800 )
CTAS=${CTAS:-16}
THREADS=${THREADS:-256}
WARP=${WARP:-1}
HANDLER=${HANDLER:-cpu}
export NVSHMEM_IBGDA_NIC_HANDLER=$HANDLER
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
qpact_touched,qpact_idle_touched,qpact_min,qpact_max,qpact_sum,qpact_expect,validate_bad,rcode,cell_s,target,\
xmit_bytes,rcv_bytes,xmit_pkts,rcv_pkts,xmit_wait,rx_write_req,err_delta"
NEXTRA=$(awk -F, '{print NF}' <<<"$EXTRA")     # tag is field NF-NEXTRA+1 of a row

OUT="$HERE/results/knee_review/$STAMP"; mkdir -p "$OUT"
CSV="$OUT/k4_rate.csv"; echo "$HDR,$EXTRA" > "$CSV"
PFQ="$OUT/pfq.csv"
echo "tag,qps,bidir,client,server,bytes,iters,bw_avg_gbps,mpps,rc,c_xmit_bytes,c_rcv_bytes,c_xmit_pkts,c_rcv_pkts,c_xmit_wait,c_rx_write_req,s_xmit_bytes,s_rcv_bytes,s_xmit_pkts,s_rcv_pkts,s_xmit_wait,s_rx_write_req,err_delta" > "$PFQ"
for i in $(seq 0 $((NPES - 1))); do echo "$i ${H[$i]}"; done > "$OUT/hosts.txt"
{ echo "== $(date -u) STAMP=$STAMP JOB=${SLURM_JOB_ID:-} NODES=$SLURM_JOB_NODELIST sender=${H[0]} target=${H[1]}"
  echo "== sched=[$SCHED] pool=$POOL iters=$ITERS ctas=$CTAS threads=$THREADS warp=$WARP"
  echo "== pkt=[$PKT_CELLS] x$PKT_REPS pay_bytes=[$PAY_BYTES] pay=[$PAY_CELLS] x$PAY_REPS burst=[$BURST_B] target_d=[$TARGET_D] R=$TARGET_R A=$TARGET_A"
  echo "== bin=$BIN oldbin=$OLDBIN nvenv=$NVENV dev=$DEV"
  md5sum "$BIN" "$OLDBIN" "$HERE/Experiments/ibgda_bench.cu"
  echo "NVSHMEM: $(strings $NVSHMEM_HOME/lib/libnvshmem_host.so | grep -m1 -E '^3\.[0-9]+\.[0-9]+')"
  echo "perftest: $(ib_write_bw --version 2>&1 | head -1)"
  echo "== counter units: counters/port_{xmit,rcv}_data are 32-bit words (x4 = bytes; LRH..ICRC, VCRC excluded);"
  echo "   port_{xmit,rcv}_packets count every packet incl. ACKs; port_xmit_wait = ticks the port had data but no"
  echo "   credit (only ratios between cells are used); hw_counters/rx_write_requests = RDMA WRITE requests served."
  for h in "${H[@]}"; do
    echo "--- $h"
    srun --overlap -w "$h" -N1 -n1 bash -c "nvidia-smi --query-gpu=name,driver_version,clocks.max.sm --format=csv,noheader | head -1; \
      ibv_devinfo -v -d $DEV | grep -E 'fw_ver|board_id|max_qp:|max_qp_wr|state|active_mtu|link_layer'; \
      cat /sys/class/infiniband/$DEV/ports/1/rate; cat /sys/class/infiniband/$DEV/device/numa_node; \
      lscpu | grep -E 'Model name|NUMA node\(s\)'" 2>&1
  done
} > "$OUT/versions.txt" 2>&1
env | sort > "$OUT/env.txt"

# error gate: every one of these must show a zero delta on every node
ERRCTRS=(out_of_buffer local_ack_timeout_err packet_seq_err req_cqe_error duplicate_request rnr_nak_retry_err \
         implied_nak_seq_err resp_cqe_error out_of_sequence req_remote_access_errors resp_remote_access_errors \
         resp_local_length_error req_remote_invalid_request port_xmit_discards port_rcv_errors)
snap() {  # snap <tag>: every counter and hw_counter, every node, in parallel
  local h pids=()
  for h in "${H[@]}"; do
    srun --overlap -w "$h" -N1 -n1 bash -c "
      cd /sys/class/infiniband/$DEV/ports/1 && for f in counters/* hw_counters/*; do
        echo \"\$(basename \$f)=\$(cat \$f 2>/dev/null)\"; done" > "$OUT/ctr_${h}_$1.txt" 2>/dev/null &
    pids+=($!)
  done
  wait "${pids[@]}" 2>/dev/null || true
}
# ctr_delta_host <tag> <host> <name> -> integer delta of one counter (or na)
ctr_delta_host() {
  local pre="$OUT/ctr_$2_$1_pre.txt" post="$OUT/ctr_$2_$1_post.txt"
  [[ -s $pre && -s $post ]] || { echo na; return; }
  local a b; a=$(grep -m1 -oE "^$3=[0-9]+" "$pre" | cut -d= -f2); b=$(grep -m1 -oE "^$3=[0-9]+" "$post" | cut -d= -f2)
  [[ -n $a && -n $b ]] && echo $(( b - a )) || echo na
}
# err_sum_host <tag> <host> -> sum of error-counter deltas
err_sum_host() {
  local e=0 c d
  for c in "${ERRCTRS[@]}"; do d=$(ctr_delta_host "$1" "$2" "$c"); [[ $d != na ]] && e=$(( e + d )); done
  echo "$e"
}
# host_deltas <tag> <host> -> "xmit_bytes,rcv_bytes,xmit_pkts,rcv_pkts,xmit_wait,rx_write_req,err"
host_deltas() {
  local xb rb; xb=$(ctr_delta_host "$1" "$2" port_xmit_data); rb=$(ctr_delta_host "$1" "$2" port_rcv_data)
  [[ $xb != na ]] && xb=$(( xb * 4 )); [[ $rb != na ]] && rb=$(( rb * 4 ))
  echo "$xb,$rb,$(ctr_delta_host "$1" "$2" port_xmit_packets),$(ctr_delta_host "$1" "$2" port_rcv_packets),$(ctr_delta_host "$1" "$2" port_xmit_wait),$(ctr_delta_host "$1" "$2" rx_write_requests),$(err_sum_host "$1" "$2")"
}

# run_cell <tag> <arm> <bin> <pool> <active> <peers> <drivers> <burst> <warp> <ctas> <threads> <rep> <target> <bench args...>
run_cell() {
  local tag=$1 arm=$2 bin=$3 pool=$4 active=$5 peers=$6 drivers=$7 burst=$8 warp=$9 ctas=${10} threads=${11} rep=${12} target=${13}; shift 13
  local raw="$OUT/raw_${tag}.log"
  local depth=${NVSHMEM_QP_DEPTH:-1024}
  echo "-- $tag (arm=$arm pool=$pool active=$active peers=$peers drivers=$drivers target=$target burst=$burst warp=$warp grid=${ctas}x${threads} rep=$rep) $(date -u +%H:%M:%S)" >&2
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
  declare -A HD=(); local h errall=0
  for h in "${H[@]}"; do HD[$h]=$(host_deltas "$tag" "$h"); errall=$(( errall + ${HD[$h]##*,} )); done
  if [[ -n $rows ]]; then
    local line rh
    while IFS= read -r line; do
      rh=$(awk -F, '{print $2}' <<<"$line")
      echo "$line,$tag,$arm,$pool,$active,$peers,$drivers,$burst,$warp,$ctas,$threads,$depth,$rep,${hline:-none},${f[0]:-na},${f[1]:-na},${f[2]:-na},${f[3]:-na},${f[4]:-na},${f[5]:-na},${f[6]:-na},${f[7]:-na},${val:-na},$rcode,$cell_s,$target,${HD[$rh]:-na,na,na,na,na,na,na}" >> "$CSV"
    done <<<"$rows"
  fi
  local mmps
  mmps=$(echo "$rows" | awk -F, '{v[NR]=$10; s+=$10; g+=$11} END{n=asort(v); if(n) printf "min=%.1f med=%.1f max=%.1f sum=%.1f gbps_sum=%.2f n=%d", v[1], v[int((n+1)/2)], v[n], s, g, n}')
  # bytes per message on PE0's port (its own messages), for the on-line sanity check
  local m0 bpm=na; m0=$(echo "$rows" | awk -F, -v h="${H[0]}" '$2==h{s+=$8} END{print s+0}')
  local xb0=${HD[${H[0]}]%%,*}
  [[ $xb0 != na && $m0 -gt 0 ]] && bpm=$(awk -v x="$xb0" -v m="$m0" 'BEGIN{printf "%.1f", x/m}')
  echo "   ${mmps:-none} handler=${hline:-none} post_ms=${f[0]:-na} drain_ms=${f[1]:-na} touched=${f[2]:-na}/${active} idle_touched=${f[3]:-na} sum/expect=${f[6]:-na}/${f[7]:-na} validate_bad=${val:-na} rc=$rcode ${cell_s}s pe0_wire=${bpm}B/msg err_all=$errall" >&2
  [[ $rcode -ne 0 ]] && echo "   !! rc=$rcode for $tag" >&2
  [[ $errall -ne 0 ]] && echo "   !! error counters moved: $(for h in "${H[@]}"; do e=${HD[$h]##*,}; [[ $e != 0 ]] && echo -n "$h=$e "; done)" >&2
  grep -E "ERROR|error|WARN" "$raw" | grep -v "cudaHostRegister\|CPU fallback" | head -3 >&2
  gzip -f "$raw"
  return 0
}
# aq_cell <tag> <arm> <active> <peers> <drivers> <rep> [bytes] [burst] [target] [warp]
aq_cell() {
  local B=${7:-8} burst=${8:-1} target=${9:--1} w=${10:-$WARP}
  local it=${ITERS_BY_SIZE[$B]:-$ITERS}
  local targs=(); [[ $target -ge 0 ]] && targs=(--aq-target "$target")
  run_cell "$1" "$2" "$BIN" "$POOL" "$3" "$4" "$5" "$burst" "$w" "$CTAS" "$THREADS" "$6" "$target" \
    --mode activeqp --bytes "$B" --iters "$it" --active-qps "$3" --active-peers "$4" --aq-drivers "$5" \
    --qp-burst "$burst" --qp-warp "$w" --boost-ms 200 ${targs[@]+"${targs[@]}"}
}
# stock_cell <tag> <arm> <bin> <rc> <ctas> <rep>: stage-1 style msgrate, even ranks -> ring successor
stock_cell() {
  run_cell "$1" "$2" "$3" "$4" "$4" 1 -1 0 0 "$5" 256 "$6" -1 \
    --mode msgrate --bytes 8 --iters 4000 --boost-ms 200
}
# min over the driver rows of a tag (tag = field NF-NEXTRA+1; base rows have 24 or 29 fields)
min_of() { awk -F, -v t="$1" -v e="$NEXTRA" '{tag=$(NF-e+1)} tag==t{if(m==""||$10+0<m+0)m=$10} END{if(m!="") printf "%.1f", m; else print "na"}' "$CSV"; }
# err_all_of <tag>: error-counter deltas summed over every node
err_all_of() { local h e=0; for h in "${H[@]}"; do e=$(( e + $(err_sum_host "$1" "$h") )); done; echo "$e"; }

# pfq_cell <tag> <qps> <bidir 0|1>: ib_write_bw between H[0] (client) and H[1] (server), counters around
pfq_cell() {
  local tag=$1 q=$2 b=$3 bflag=""; [[ $b == 1 ]] && bflag="-b"
  echo "-- $tag (ib_write_bw -q $q $bflag $PFQ_ARGS) $(date -u +%H:%M:%S)" >&2
  snap "${tag}_pre"
  timeout 200 srun --overlap -w "${H[1]}" -N1 -n1 ib_write_bw -d "$DEV" -q "$q" $bflag $PFQ_ARGS -p 18516 > "$OUT/pfq_${tag}_server.log" 2>&1 &
  local spid=$!
  sleep 4
  timeout 180 srun --overlap -w "${H[0]}" -N1 -n1 ib_write_bw -d "$DEV" -q "$q" $bflag $PFQ_ARGS -p 18516 "${H[1]}" > "$OUT/pfq_${tag}_client.log" 2>&1
  local rc=$?
  wait $spid 2>/dev/null
  snap "${tag}_post"
  # result line: "#bytes #iterations BW peak[Gb/sec] BW average[Gb/sec] MsgRate[Mpps]"
  local line; line=$(grep -E '^ *8 +[0-9]+ ' "$OUT/pfq_${tag}_client.log" | tail -1)
  local it bw mr; it=$(awk '{print $2}' <<<"$line"); bw=$(awk '{print $4}' <<<"$line"); mr=$(awk '{print $5}' <<<"$line")
  local c s; c=$(host_deltas "$tag" "${H[0]}"); s=$(host_deltas "$tag" "${H[1]}")
  local ce=${c##*,} se=${s##*,}
  echo "$tag,$q,$b,${H[0]},${H[1]},8,${it:-na},${bw:-na},${mr:-na},$rc,${c%,*},${s%,*},$(( ce + se ))" >> "$PFQ"
  echo "   qps=$q bidir=$b bw=${bw:-na} Gb/s msgrate=${mr:-na} Mpps rc=$rc err=$(( ce + se ))" >&2
  [[ -z $line ]] && grep -iE "error|fail|invalid|too many" "$OUT/pfq_${tag}_client.log" "$OUT/pfq_${tag}_server.log" | head -3 >&2
}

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
  # new-binary activeqp twin of the K4 flat cell (ring mapping unchanged by --aq-target)
  aq_cell pf_new_aq1024 pf_aq 1024 1 1 0
  a16=$(min_of pf_old_rc16); a16b=$(min_of pf_old_rc16b); n16=$(min_of pf_new_rc16); naq=$(min_of pf_new_aq1024)
  errs=$(( $(err_all_of pf_old_rc16) + $(err_all_of pf_old_rc16b) + $(err_all_of pf_new_rc16) + $(err_all_of pf_new_aq1024) ))
  echo "   preflight: min over pairs rc16=$a16 / $a16b (ref $PF_REF) newbin=$n16 newbin_aq1024=$naq (k4: 241.6) err_delta_sum=$errs" >&2
  ok=$(awk -v a="$a16" -v b="$a16b" -v r="$PF_REF" -v m="$PF_MIN" -v e="$errs" 'BEGIN{print (a+0>=r*m && b+0>=r*m && e==0) ? 1 : 0}')
  if [[ $ok != 1 ]]; then
    echo "!! PREFLIGHT FAILED (a pair below ${PF_MIN}x${PF_REF} or error counters moved); see the raw rows for the slow host" >&2
    [[ ${PREFLIGHT_ABORT:-1} -eq 1 ]] && { echo "!! aborting (PREFLIGHT_ABORT=0 to continue anyway)" >&2; exit 3; }
  else
    echo "   PREFLIGHT OK" >&2
  fi ;;
pfq)
  echo "===== pfq: ib_write_bw -q sweep, ${H[0]} -> ${H[1]}  $(date -u)" >&2
  for q in $PFQ_QPS; do pfq_cell "pq_u_q${q}" "$q" 0; pfq_cell "pq_b_q${q}" "$q" 1; done ;;
pkt)
  for REP in $(seq 1 "$PKT_REPS"); do
    echo "===== pkt pass $REP: uni (PE0 drives, receivers idle) then all (every PE drives)  $(date -u)" >&2
    for C in $PKT_CELLS; do A=${C%:*}; K=${C#*:}; aq_cell "un_a${A}_k${K}_p${REP}" uni "$A" "$K" 1 "$REP"; done
    for C in $PKT_CELLS; do A=${C%:*}; K=${C#*:}; aq_cell "al_a${A}_k${K}_p${REP}" all "$A" "$K" 0 "$REP"; done
  done ;;
half)
  # PEs 0..3 drive 4 ring successors: PE0 sends only (to busy receivers), PE3
  # serves 3 senders and sends to receive-only PEs 4-7 (k4_45818045 geometry)
  echo "===== half (drivers=$HALF_D)  $(date -u)" >&2
  for C in $HALF_CELLS; do A=${C%:*}; K=${C#*:}; aq_cell "hf_a${A}_k${K}_p1" half "$A" "$K" "$HALF_D" 1; done ;;
pay)
  for REP in $(seq 1 "$PAY_REPS"); do
    echo "===== pay pass $REP: bytes in [$PAY_BYTES], uni and all  $(date -u)" >&2
    for B in $PAY_BYTES; do
      for C in $PAY_CELLS; do A=${C%:*}; K=${C#*:}
        aq_cell "py_un_b${B}_a${A}_k${K}_p${REP}" uni "$A" "$K" 1 "$REP" "$B"
        aq_cell "py_al_b${B}_a${A}_k${K}_p${REP}" all "$A" "$K" 0 "$REP" "$B"
      done
    done
  done ;;
burst)
  for REP in $(seq 1 "$BURST_REPS"); do
    echo "===== burst pass $REP: --qp-burst in [$BURST_B], all arm  $(date -u)" >&2
    for Bq in $BURST_B; do
      for C in $BURST_CELLS; do A=${C%:*}; K=${C#*:}; aq_cell "bs_al_q${Bq}_a${A}_k${K}_p${REP}" all "$A" "$K" 0 "$REP" 8 "$Bq"; done
    done
    aq_cell "bs_un_q256_a4096_k4_p${REP}" uni 4096 4 1 "$REP" 8 256
  done ;;
target)
  for REP in $(seq 1 "$TARGET_REPS"); do
    echo "===== target pass $REP: drivers in [$TARGET_D] x $TARGET_A QPs -> receive-only PE $TARGET_R  $(date -u)" >&2
    for D in $TARGET_D; do aq_cell "tg_d${D}_a${TARGET_A}_p${REP}" target "$TARGET_A" 1 "$D" "$REP" 8 1 "$TARGET_R"; done
  done ;;
*) echo "!! unknown sched $S" >&2 ;;
esac
done
echo "===== k4pkt done -> $OUT  $(date -u)" >&2
