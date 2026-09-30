#!/usr/bin/env bash
# K2 on MareNostrum 5: host-verbs control with a matched access
# pattern. hostknee_bench_mn5 (RC WRITE 8 B, client rank 0 -> server rank 1,
# same NIC pair geometry as E5) in four legs, each at q QPs and in both CQ
# topologies (one CQ per client thread = E5 headline; one CQ per QP = the
# GPU path's topology, --cq-per-qp):
#   fine   post_list 1, inflight 1, T in {8,16}: one WQE per QP visit, reuse
#          distance = q/T per thread -- the GPU kernel's access pattern.
#   mid    post_list 1, inflight 8, T=8: one WQE per doorbell but 8 outstanding
#          per QP (bridges fine and deep).
#   deep   post_list 16, inflight 8, T=8: the E5 headline (128 WQEs per visit).
#   serial T=1 --serial: one WR outstanding in the process, per-message RTT.
# q in {256 512 1024 1344 2048 4096 8192}; 1344 stands in for the 1,350 knee.
#
# Usage (inside a 2-node allocation, full nodes so T=16 threads get cores on
# the NIC's socket):  [REPS=2] [STAMP=...] [DEV=mlx5_0] scripts/knee/run_knee_k2_mn5.sh [fine mid deep serial]
set -uo pipefail
HERE="$(cd "$(dirname "$0")/../.." && pwd)"
STAMP=${STAMP:-$(date -u +%Y%m%dT%H%M%SZ)}
DEV=${DEV:-mlx5_0}
REPS=${REPS:-2}
QS=${QS:-"256 512 1024 1344 2048 4096 8192"}
OMPI=${OMPI:-/gpfs/apps/MN5/ACC/OPENMPI/4.1.5-UCX1.16.0/GCC}
UCXL=${UCXL:-/gpfs/apps/MN5/ACC/UCX/1.16.0/lib}
export LD_LIBRARY_PATH=$OMPI/lib:/apps/ACC/CUDA/12.6/lib64:$UCXL${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}
BIN=${BIN:-$HERE/Experiments/hostknee_bench_mn5}
CPUS=${CPUS:-80}
SRUN="srun --mpi=pmi2 -N2 -n2 --ntasks-per-node=1 -c $CPUS --overlap --export=ALL"
H=( $(scontrol show hostnames "$SLURM_JOB_NODELIST") )
[[ ${#H[@]} -ge 2 ]] || { echo "need 2 nodes" >&2; exit 2; }

OUT="$HERE/results/knee/$STAMP"; mkdir -p "$OUT"; RAW="$OUT/raw.log"
CSV="$OUT/k2_hostknee.csv"
LCSV="$OUT/k2_serial_lat.csv"
echo "conn,qps,post_list,inflight,bytes,threads,cq,leg,rep,mmps,gbps,setup_ms,client" > "$CSV"
echo "conn,qps,bytes,cq,rep,p50_ns,p90_ns,p99_ns,mean_ns,client" > "$LCSV"

# Pin worker threads to the NIC's socket: thread t runs on core CPU+t.
NUMA=$(srun -w "${H[0]}" -N1 -n1 --overlap bash -c "cat /sys/class/infiniband/$DEV/device/numa_node" 2>/dev/null | tail -n 1)
CORES=$(srun -w "${H[0]}" -N1 -n1 --overlap bash -c "lscpu -p=CPU,NODE | grep -v '^#' | awk -F, -v n=${NUMA:-0} '\$2==n{print \$1}' | tr '\n' ' '" 2>/dev/null | tail -n 1)
CPU=${CPU:-$(echo "$CORES" | awk '{print $3}')}
{ echo "== $(date -u) STAMP=$STAMP JOB=${SLURM_JOB_ID:-} NODES=${SLURM_JOB_NODELIST:-}"
  echo "== dev=$DEV numa=$NUMA cores_on_numa=[$CORES] cpu_base=$CPU reps=$REPS qs=[$QS]"
  ls -la "$BIN"
  srun -w "${H[0]}" -N1 -n1 --overlap bash -c "ibv_devinfo -d $DEV | grep -E 'fw_ver|board_id'; lscpu | grep -E 'Model name|NUMA|Thread'"
} > "$OUT/versions.txt" 2>&1
env | sort > "$OUT/env.txt"

# run_cell <leg> <threads> <qps> <post_list> <inflight> <cqflag> <rep>
run_cell() {
  local leg=$1 T=$2 N=$3 PL=$4 IF=$5 CQF=$6 r=$7
  local extra=""; [[ $leg == serial ]] && extra="--serial"
  local cqn="cq_per_thread"; [[ -n $CQF ]] && cqn="cq_per_qp"
  echo "### leg=$leg T=$T q=$N pl=$PL if=$IF $cqn rep=$r $(date -u +%H:%M:%S)" >> "$RAW"
  local out
  out=$( (timeout 300 $SRUN "$BIN" --dev "$DEV" --qps "$N" --threads "$T" --post-list "$PL" \
            --inflight "$IF" --cpu "$CPU" $CQF $extra 2>>"$RAW") | grep "^hostknee" )
  local row; row=$(echo "$out" | grep "^hostknee," | head -n 1)
  # hostknee,RC,qps,post_list,inflight,bytes,threads,mmps,gbps,setup_ms,host,cq
  if [[ -n "$row" ]]; then
    echo "$row" | awk -F, -v r="$r" -v leg="$leg" '{OFS=","; print $2,$3,$4,$5,$6,$7,$12,leg,r,$8,$9,$10,$11}' >> "$CSV"
    echo "-- $leg T=$T q=$N pl=$PL if=$IF $cqn rep=$r: $(echo "$row" | cut -d, -f8) Mpps" >&2
  else
    echo "-- $leg T=$T q=$N pl=$PL if=$IF $cqn rep=$r: FAILED (see raw.log)" >&2
  fi
  local lrow; lrow=$(echo "$out" | grep "^hostknee_lat," | head -n 1)
  # hostknee_lat,RC,qps,1,1,bytes,1,p50,p90,p99,mean,host,cq
  [[ -n "$lrow" ]] && echo "$lrow" | awk -F, -v r="$r" '{OFS=","; print $2,$3,$6,$13,r,$8,$9,$10,$11,$12}' >> "$LCSV"
  return 0
}

LEGS=${*:-"fine mid deep serial"}
for r in $(seq 1 "$REPS"); do
  echo "===== pass $r/$REPS $(date -u)" >&2
  for LEG in $LEGS; do
    for CQF in "" "--cq-per-qp"; do
      for N in $QS; do
        case "$LEG" in
          fine)   for T in ${FINE_TS:-8 16}; do run_cell fine "$T" "$N" 1 1 "$CQF" "$r"; done ;;
          mid)    run_cell mid  8 "$N" 1  8 "$CQF" "$r" ;;
          deep)   run_cell deep 8 "$N" 16 8 "$CQF" "$r" ;;
          serial) run_cell serial 1 "$N" 1 1 "$CQF" "$r" ;;
        esac
      done
    done
  done
done
echo "===== K2 done -> $OUT $(date -u)" >&2
