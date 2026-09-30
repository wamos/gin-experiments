#!/usr/bin/env bash
# Axis ICM, stage 1, on MareNostrum 5 (P-H100) -- experiment A2.
#
# Question: find or bound the NIC context-cache knee with ACTIVE QPs. MN5 has
# no full IBGDA (open kernel module, no PeerMappingOverride), so the doorbell
# writer is NVSHMEM's CPU handler. The NIC-side state under test -- QP contexts, CQs, MRs in ICM --
# is identical whether an SM or a CPU thread rings the doorbell; the submitter
# is not the quantity under test.
#
# The CPU handler adds its own confound: the forwarding thread polls every QP's
# produced index (through gdrcopy BAR reads in the default backend), so a knee
# could be handler polling, not ICM. The control is the second backend:
# cpu_host_memory keeps the same NIC-side context count but polls plain host
# memory. A knee at the same active-QP count in BOTH backends is NIC-side; a
# knee only under gdrcopy is the handler's.
#
# Axes:
#   A:  active QPs = #CTAs = RC/PE in {1..256}, map by cta, msgrate 8 B.
#       Run under both cpu (gdrcopy) and cpu_host_memory backends.
#   B:  fixed 16 CTAs x 256 threads, map by warp, RC in {16..256} -> active =
#       min(128, RC) with the grid unchanged (separates QP count from CTAs).
#   P:  latency probe: latload, rtt probe vs --bg-ctas = N background CTAs on
#       the same NIC (active QPs ~= N, map by cta). p50/p99 of the probe is the
#       latency arm of the knee search.
#   C (mini-gda floor): NOT RUNNABLE on MN5 -- mapping the UAR into the GPU is
#       exactly what this platform forbids. Recorded as a platform limit.
#
# Engagement rule: a datapoint counts only if the log says
# which NIC handler ran. Every point greps "NIC handler will be" from its raw
# log into the handler column; anything unexpected is discarded in analysis.
#
# Usage (inside an salloc with >= 2 nodes x >= 1 GPU):
#   [NODES=n1,n2] [STAMP=...] scripts/knee/run_icm_mn5.sh a b p
set -uo pipefail
HERE="$(cd "$(dirname "$0")/../.." && pwd)"
NVENV=${NVENV:-env/nvshmem345_mn5.sh}
source "$HERE/$NVENV"
NODES=${NODES:-}
STAMP=${STAMP:-$(date -u +%Y%m%dT%H%M%SZ)}
BIN=${BIN:-$HERE/Experiments/ibgda_bench_mn5}
DEV=${DEV:-mlx5_0}
SRUN="srun --mpi=pmi2 ${NODES:+-w $NODES} -N2 -n2 --ntasks-per-node=1 \
      --gpus-per-task=1 --overlap --export=ALL"

HDR="mode,host,transport,bytes,ctas,threads,iters,msgs,ms,mmps,gbps,p50_ns,p99_ns,pe,\
sm_mhz,min_ns,p10_ns,p90_ns,p999_ns,max_ns,mean_ns,p50_first_ns,bg_ctas,bg_mmps"

OUT="$HERE/results/axisICM_mn5/$STAMP"; mkdir -p "$OUT"

# ------------------------------------------------- environment capture (A2)
{ echo "== $(date -u) STAMP=$STAMP NODES=${NODES:-$SLURM_JOB_NODELIST} JOB=${SLURM_JOB_ID:-}"
  nvidia-smi --query-gpu=name,driver_version --format=csv,noheader | head -1
  nvcc --version | grep release
  ibv_devinfo -d "$DEV" | grep -E "fw_ver|board_id"
  echo "NVSHMEM: $(strings $NVSHMEM_HOME/lib/libnvshmem_host.so | grep -m1 -E '^3\.[0-9]+\.[0-9]+')"
} > "$OUT/versions.txt" 2>&1
env | sort > "$OUT/env.txt"

CTRS=(out_of_buffer local_ack_timeout_err packet_seq_err req_cqe_error duplicate_request)
snap() {  # snap <tag> -- hw_counters + port_xmit_data on both nodes
  for h in $(scontrol show hostnames "${NODES:-$SLURM_JOB_NODELIST}" 2>/dev/null); do
    srun --overlap -w "$h" -N1 -n1 bash -c "
      { for c in ${CTRS[*]}; do
          echo -n \"\$c=\$(cat /sys/class/infiniband/$DEV/ports/1/hw_counters/\$c 2>/dev/null) \"
        done
        echo \"port_xmit_data=\$(cat /sys/class/infiniband/$DEV/ports/1/counters/port_xmit_data 2>/dev/null)\"
      }" > "$OUT/ctr_${h}_$1.txt" 2>/dev/null || true
  done
}

# iters chosen so every point moves >= ~5M messages (short runs report noise)
iters_for() { local n=$1
  if   (( n <= 4 ));   then echo 40000
  elif (( n <= 8 ));   then echo 20000
  elif (( n <= 64 ));  then echo 4000
  else                      echo 1000; fi
}

# run_point <csv> <tag> <handler> <rc> <mapby> <extra bench args...>
run_point() {
  local csv=$1 tag=$2 handler=$3 rc=$4 mapby=$5; shift 5
  local raw="$OUT/raw_${tag}.log"
  echo "-- $tag (handler=$handler rc=$rc map=$mapby)" >&2
  snap "${tag}_pre"
  ( export NVSHMEM_IBGDA_NUM_RC_PER_PE=$rc NVSHMEM_IBGDA_RC_MAP_BY=$mapby \
           NVSHMEM_IBGDA_NIC_HANDLER=$handler
    timeout 600 $SRUN "$BIN" "$@" ) > "$raw" 2>&1
  local rcode=$?
  snap "${tag}_post"
  local hline; hline=$(grep -m1 -oE "NIC handler will be [A-Za-z_ ]+ backend" "$raw" \
                       | sed 's/NIC handler will be //; s/ backend//; s/ /_/g')
  local val; val=$(grep -m1 -oE "VALIDATE .* mismatched=[0-9]+" "$raw" | grep -oE "[0-9]+$")
  grep -hE "^(msgrate|latload|rtt|put_lat)," "$raw" \
    | sed "s/\$/,$tag,$rc,$mapby,${hline:-none},${val:-na},$rcode/" >> "$csv"
  [[ $rcode -ne 0 ]] && echo "   !! rc=$rcode for $tag" >&2
  return 0
}

EXTRA="tag,rc_per_pe,map_by,handler,validate_bad,rcode"

for AXIS in "$@"; do
case "$AXIS" in

# --- A: active QPs = #CTAs = RC/PE, map by cta, both handler backends ------
a) CSV="$OUT/axisICM_a.csv"; echo "$HDR,$EXTRA" > "$CSV"
   for H in cpu cpu_host_memory; do
     for N in 1 2 4 8 16 32 64 128 256; do
       run_point "$CSV" "a_${H}_$N" "$H" "$N" cta \
         --mode msgrate --bytes 8 --iters "$(iters_for $N)" \
         --ctas "$N" --threads 256 --boost-ms 200
     done
   done ;;

# --- B: fixed grid, active QPs scaled by warp mapping ----------------------
b) CSV="$OUT/axisICM_b.csv"; echo "$HDR,$EXTRA" > "$CSV"
   for N in 16 32 64 128 256; do
     run_point "$CSV" "b_cpu_$N" cpu "$N" warp \
       --mode msgrate --bytes 8 --iters 4000 --ctas 16 --threads 256 --boost-ms 200
   done ;;

# --- P: rtt probe vs co-scaled background CTAs (latency arm) ---------------
p) CSV="$OUT/axisICM_p.csv"; echo "$HDR,$EXTRA" > "$CSV"
   for N in 1 4 16 32 64 128 256; do
     run_point "$CSV" "p_cpu_$N" cpu "$N" cta \
       --mode latload --bytes 8 --iters 2000 --bg-ctas "$N" --boost-ms 200
   done ;;

*) echo "unknown ICM axis $AXIS" >&2 ;;
esac
done
echo "===== axisICM_mn5 done -> $OUT" >&2
