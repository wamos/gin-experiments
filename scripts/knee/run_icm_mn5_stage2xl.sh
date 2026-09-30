#!/usr/bin/env bash
# Axis ICM, stage 2 XL, on MareNostrum 5 -- A2 destination cycling at 256 nodes.
#
# Same experiment as run_icm_mn5_stage2.sh (see its header) scaled to
# 256 nodes x 4 GPUs = 1024 PEs, i.e. up to RC x (npes-1) ~= 16k active
# send-side RC contexts per NIC at RC=16 -- an order of magnitude past any
# published knee position. Differences from the base script, all scale-driven:
#
#   - snap() is one parallel srun over all nodes writing a single
#     hostname-prefixed file, not a per-node ssh/srun loop (256 sequential
#     steps per snapshot would cost minutes each).
#   - per-point timeout grows with npes (QP creation is O(RC x npes) per PE;
#     at npes=1024, RC=16 each PE brings up ~16k QPs before the first byte).
#   - NPES_LIST defaults DESCENDING: the 1024-PE cells run first on fresh
#     nodes; if the wall clock expires, it is the small (elsewhere-covered)
#     points that are lost, not the headline ones.
#
# Every job writes to its own results/axisICM_mn5/$STAMP directory (stamp
# carries the job id), so re-runs never overwrite earlier data.
set -uo pipefail
HERE="$(cd "$(dirname "$0")/../.." && pwd)"
NVENV=${NVENV:-env/nvshmem345_mn5.sh}
source "$HERE/$NVENV"
export NVSHMEM_DISABLE_P2P=1
STAMP=${STAMP:-$(date -u +%Y%m%dT%H%M%SZ)}
BIN=${BIN:-$HERE/Experiments/ibgda_bench_mn5}
IBDEVS="mlx5_0 mlx5_1 mlx5_4 mlx5_5"
RCS=${RCS:-"2 8 16"}
NPES_LIST=${NPES_LIST:-"1024 512 256 128"}
NNODES=$(scontrol show hostnames "$SLURM_JOB_NODELIST" | wc -l)

HDR="mode,host,transport,bytes,ctas,threads,iters,msgs,ms,mmps,gbps,p50_ns,p99_ns,pe,\
sm_mhz,min_ns,p10_ns,p90_ns,p999_ns,max_ns,mean_ns,p50_first_ns,bg_ctas,bg_mmps"
EXTRA="tag,npes,rc_per_pe,cycle_peers,handler,validate_bad,rcode"

OUT="$HERE/results/axisICM_mn5/$STAMP"; mkdir -p "$OUT"
{ echo "== $(date -u) STAMP=$STAMP JOB=${SLURM_JOB_ID:-} NNODES=$NNODES NODES=$SLURM_JOB_NODELIST"
  nvidia-smi --query-gpu=name,driver_version --format=csv,noheader | head -1
  ibv_devinfo -d mlx5_0 | grep -E "fw_ver|board_id"
} > "$OUT/versions.txt" 2>&1
env | sort > "$OUT/env.txt"

snap() {  # snap <tag> -- one parallel step, hostname-prefixed lines, one file
  timeout 300 srun --overlap -N "$NNODES" -n "$NNODES" --ntasks-per-node=1 \
    bash -c 'h=$(hostname)
      for d in '"$IBDEVS"'; do
        line="$h $d xmit=$(cat /sys/class/infiniband/$d/ports/1/counters/port_xmit_data 2>/dev/null)"
        for c in out_of_buffer local_ack_timeout_err packet_seq_err req_cqe_error; do
          line="$line $c=$(cat /sys/class/infiniband/$d/ports/1/hw_counters/$c 2>/dev/null)"
        done
        echo "$line"
      done' > "$OUT/ctr_$1.txt" 2>/dev/null || true
}

# run_point <csv> <tag> <npes> <rc> <cycle> <extra bench args...>
run_point() {
  local csv=$1 tag=$2 np=$3 rc=$4 cyc=$5; shift 5
  # NVSHMEM aborts unless every node hosts the SAME number of PEs (learned at
  # npes=256 on 100 nodes: 56 nodes x3 + 44 x2 -> bootstrap status 7). Use the
  # fewest nodes that divide npes evenly at <=4 PEs/node.
  local nodes tpn
  if   (( np % 4 == 0 && np / 4 <= NNODES )); then nodes=$(( np / 4 ))
  elif (( np % 2 == 0 && np / 2 <= NNODES )); then nodes=$(( np / 2 ))
  elif (( np <= NNODES ));                    then nodes=$np
  else echo "   !! npes=$np does not fit $NNODES nodes evenly, skipping" >&2; return 0
  fi
  tpn=$(( np / nodes ))
  local timo=$(( 600 + 2 * np ))
  local raw="$OUT/raw_${tag}.log"
  echo "-- $(date -u +%H:%M:%S) $tag (npes=$np nodes=$nodes tpn=$tpn rc=$rc cycle=$cyc timeout=$timo)" >&2
  snap "${tag}_pre"
  ( export NVSHMEM_IBGDA_NUM_RC_PER_PE=$rc NVSHMEM_IBGDA_RC_MAP_BY=cta
    timeout "$timo" srun --mpi=pmi2 -N "$nodes" -n "$np" --ntasks-per-node="$tpn" \
      --distribution=cyclic --gpus-per-task=1 --overlap --export=ALL \
      "$BIN" "$@" ) > "$raw" 2>&1
  local rcode=$?
  snap "${tag}_post"
  local hline; hline=$(grep -m1 -oE "NIC handler will be [A-Za-z_ ]+ backend" "$raw" \
                       | sed 's/NIC handler will be //; s/ backend//; s/ /_/g')
  local val; val=$(grep -hoE "mismatched=[0-9]+" "$raw" | grep -oE "[0-9]+" | sort -rn | head -1)
  grep -hE "^(msgrate|latload)," "$raw" \
    | sed "s/\$/,$tag,$np,$rc,$cyc,${hline:-none},${val:-na},$rcode/" >> "$csv"
  [[ $rcode -ne 0 ]] && echo "   !! rc=$rcode for $tag" >&2
  return 0
}

CSV_R="$OUT/axisICM_s2_rate.csv";  echo "$HDR,$EXTRA" > "$CSV_R"
CSV_L="$OUT/axisICM_s2_lat.csv";   echo "$HDR,$EXTRA" > "$CSV_L"

for NP in $NPES_LIST; do
  (( NP > NNODES * 4 )) && { echo "skip npes=$NP (> ${NNODES}x4 slots)" >&2; continue; }
  for RC in $RCS; do
    FULL=$(( NP - 1 ))
    run_point "$CSV_R" "r_np${NP}_rc${RC}_full" "$NP" "$RC" "$FULL" \
      --mode msgrate --bytes 8 --iters 2000 --ctas 16 --threads 256 \
      --cycle-peers "$FULL" --boost-ms 200
    run_point "$CSV_R" "r_np${NP}_rc${RC}_ctl2" "$NP" "$RC" 2 \
      --mode msgrate --bytes 8 --iters 2000 --ctas 16 --threads 256 \
      --cycle-peers 2 --boost-ms 200
    if (( NP % 2 == 0 )); then
      run_point "$CSV_L" "l_np${NP}_rc${RC}_full" "$NP" "$RC" "$FULL" \
        --mode latload --bytes 8 --iters 2000 --bg-ctas 16 \
        --cycle-peers "$FULL" --peer-xor --boost-ms 200
      run_point "$CSV_L" "l_np${NP}_rc${RC}_ctl2" "$NP" "$RC" 2 \
        --mode latload --bytes 8 --iters 2000 --bg-ctas 16 \
        --cycle-peers 2 --peer-xor --boost-ms 200
    fi
  done
done
echo "===== axisICM_mn5 stage 2 XL done -> $OUT" >&2
