#!/usr/bin/env bash
# Axis ICM, stage 2, on MareNostrum 5 -- A2 destination cycling at scale.
#
# Multiplies the active-context working set by (npes-1): every PE round-robins
# its destination over all other PEs per operation (--cycle-peers), so at
# RC_PER_PE=16 and npes=64 each NIC holds ~16 x 63 ~= 1000 active send-side RC
# contexts plus responder-side state -- the working set of a real EP deployment.
#
# Geometry: 1 PE per GPU, each PE on its own GPU+NIC (PXB pairs). PEs spread
# over as many nodes as the allocation has; NVSHMEM_DISABLE_P2P=1 forces
# same-node peers over the NIC too, so active IB contexts per NIC is always
# RC x (npes-1) regardless of how many PEs share a node.
#
# Control: same offered load, same npes, destination set
# capped at 2 peers (--cycle-peers 2) -- separates context-working-set effects
# from fan-out/congestion effects.
#
# Latency arm: latload with --peer-xor (pairwise ping-pong probe, valid at any
# even npes) over the same cycling background.
#
# MR count is constant by construction: one symmetric heap registration, all
# cycling offsets inside it (see k_msgrate in ibgda_bench.cu).
#
# Usage (inside an salloc/sbatch with N nodes x 4 GPUs):
#   [STAMP=...] [RCS="2 8 16"] [NPES_LIST="2 4 8 16 32 64"] scripts/knee/run_icm_mn5_stage2.sh
set -uo pipefail
HERE="$(cd "$(dirname "$0")/../.." && pwd)"
NVENV=${NVENV:-env/nvshmem345_mn5.sh}
source "$HERE/$NVENV"
export NVSHMEM_DISABLE_P2P=1
STAMP=${STAMP:-$(date -u +%Y%m%dT%H%M%SZ)}
BIN=${BIN:-$HERE/Experiments/ibgda_bench_mn5}
IBDEVS=(mlx5_0 mlx5_1 mlx5_4 mlx5_5)
RCS=${RCS:-"2 8 16"}
NPES_LIST=${NPES_LIST:-"2 4 8 16 32 64"}
NNODES=$(scontrol show hostnames "$SLURM_JOB_NODELIST" | wc -l)

HDR="mode,host,transport,bytes,ctas,threads,iters,msgs,ms,mmps,gbps,p50_ns,p99_ns,pe,\
sm_mhz,min_ns,p10_ns,p90_ns,p999_ns,max_ns,mean_ns,p50_first_ns,bg_ctas,bg_mmps"
EXTRA="tag,npes,rc_per_pe,cycle_peers,handler,validate_bad,rcode"

OUT="$HERE/results/axisICM_mn5/$STAMP"; mkdir -p "$OUT"
{ echo "== $(date -u) STAMP=$STAMP JOB=${SLURM_JOB_ID:-} NODES=$SLURM_JOB_NODELIST"
  nvidia-smi --query-gpu=name,driver_version --format=csv,noheader | head -1
  ibv_devinfo -d mlx5_0 | grep -E "fw_ver|board_id"
} > "$OUT/versions.txt" 2>&1
env | sort > "$OUT/env.txt"

snap() {  # snap <tag> -- port_xmit_data + error counters, all IB devs, all nodes
  for h in $(scontrol show hostnames "$SLURM_JOB_NODELIST" 2>/dev/null); do
    srun --overlap -w "$h" -N1 -n1 bash -c "
      for d in ${IBDEVS[*]}; do
        echo -n \"\$d: xmit=\$(cat /sys/class/infiniband/\$d/ports/1/counters/port_xmit_data 2>/dev/null)\"
        for c in out_of_buffer local_ack_timeout_err packet_seq_err req_cqe_error; do
          echo -n \" \$c=\$(cat /sys/class/infiniband/\$d/ports/1/hw_counters/\$c 2>/dev/null)\"
        done; echo
      done" > "$OUT/ctr_${h}_$1.txt" 2>/dev/null || true
  done
}

# run_point <csv> <tag> <npes> <rc> <cycle> <extra bench args...>
run_point() {
  local csv=$1 tag=$2 np=$3 rc=$4 cyc=$5; shift 5
  local nodes=$(( np < NNODES ? np : NNODES ))
  local tpn=$(( (np + nodes - 1) / nodes ))
  local raw="$OUT/raw_${tag}.log"
  echo "-- $tag (npes=$np nodes=$nodes tpn=$tpn rc=$rc cycle=$cyc)" >&2
  snap "${tag}_pre"
  # cyclic distribution: rank r lands on node r%nodes, so the --peer-xor probe
  # pairs (2k, 2k+1) are cross-node whenever nodes >= 2.
  ( export NVSHMEM_IBGDA_NUM_RC_PER_PE=$rc NVSHMEM_IBGDA_RC_MAP_BY=cta
    timeout 900 srun --mpi=pmi2 -N "$nodes" -n "$np" --ntasks-per-node="$tpn" \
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
    # rate, full destination set
    run_point "$CSV_R" "r_np${NP}_rc${RC}_full" "$NP" "$RC" "$FULL" \
      --mode msgrate --bytes 8 --iters 2000 --ctas 16 --threads 256 \
      --cycle-peers "$FULL" --boost-ms 200
    # rate, 2-peer control (same offered load, small working set)
    if (( NP > 3 )); then
      run_point "$CSV_R" "r_np${NP}_rc${RC}_ctl2" "$NP" "$RC" 2 \
        --mode msgrate --bytes 8 --iters 2000 --ctas 16 --threads 256 \
        --cycle-peers 2 --boost-ms 200
    fi
    # latency probe over the same cycling background (even npes only)
    if (( NP % 2 == 0 )); then
      run_point "$CSV_L" "l_np${NP}_rc${RC}_full" "$NP" "$RC" "$FULL" \
        --mode latload --bytes 8 --iters 2000 --bg-ctas 16 \
        --cycle-peers "$FULL" --peer-xor --boost-ms 200
      if (( NP > 3 )); then
        run_point "$CSV_L" "l_np${NP}_rc${RC}_ctl2" "$NP" "$RC" 2 \
          --mode latload --bytes 8 --iters 2000 --bg-ctas 16 \
          --cycle-peers 2 --peer-xor --boost-ms 200
      fi
    fi
  done
done
echo "===== axisICM_mn5 stage 2 done -> $OUT" >&2
