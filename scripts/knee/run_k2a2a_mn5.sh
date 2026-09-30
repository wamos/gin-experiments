#!/usr/bin/env bash
# Host-verbs all-to-all working-set test on MN5 -- the
# NVSHMEM-free, GPU-free twin of results/knee_review K4 (hostknee_a2a.c).
# NPES ranks on NPES nodes (one per node, mlx5_0, NUMA-0 cores), deep posting
# (post_list 16, inflight 8, T threads). Cells: (Q per peer : K peers) with
# drivers=1 (one sender, receivers idle) and drivers=0 (every NIC sends K*Q
# QPs and serves K*Q QPs from K senders). Preflight: the K2 anchor, 2 ranks,
# 1024 QPs deep (k2_45374218: 162.9 M msg/s cq_per_thread T=8) within 25 %.
set -uo pipefail
HERE="$(cd "$(dirname "$0")/../.." && pwd)"
STAMP=${STAMP:-$(date -u +%Y%m%dT%H%M%SZ)}
DEV=${DEV:-mlx5_0}
NPES=${NPES:-8}
T=${T:-8}
REPS=${REPS:-2}
CELLS=${CELLS:-"1024:1 512:2 256:4 1024:2 512:4 512:7 1024:4 1024:7"}
SCHED=${SCHED:-"preflight uni all"}
OMPI=${OMPI:-/gpfs/apps/MN5/ACC/OPENMPI/4.1.5-UCX1.16.0/GCC}
UCXL=${UCXL:-/gpfs/apps/MN5/ACC/UCX/1.16.0/lib}
export LD_LIBRARY_PATH=$OMPI/lib:$UCXL${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}
BIN=${BIN:-$HERE/Experiments/hostknee_a2a_mn5}
OLDBIN=${OLDBIN:-$HERE/Experiments/hostknee_bench_mn5}
H=( $(scontrol show hostnames "$SLURM_JOB_NODELIST") )
[[ ${#H[@]} -ge $NPES ]] || { echo "need $NPES nodes" >&2; exit 2; }
SRUN="srun --mpi=pmi2 -N$NPES -n$NPES --ntasks-per-node=1 -c 80 --overlap --export=ALL"
SRUN2="srun --mpi=pmi2 -N2 -n2 --ntasks-per-node=1 -c 80 --overlap --export=ALL -w ${H[0]},${H[1]}"
OUT="$HERE/results/knee_review/$STAMP"; mkdir -p "$OUT"; RAW="$OUT/raw.log"
CSV="$OUT/hosta2a.csv"
echo "mode,tr,npes,peers,qps_per_peer,drivers,post_list,inflight,bytes,threads,rank,mmps,setup_ms,host,tag,arm,rep,validate_bad,rcode,err_delta" > "$CSV"
NUMA=$(srun -w "${H[0]}" -N1 -n1 --overlap bash -c "cat /sys/class/infiniband/$DEV/device/numa_node" 2>/dev/null | tail -n 1)
CORES=$(srun -w "${H[0]}" -N1 -n1 --overlap bash -c "lscpu -p=CPU,NODE | grep -v '^#' | awk -F, -v n=${NUMA:-0} '\$2==n{print \$1}' | tr '\n' ' '" 2>/dev/null | tail -n 1)
CPU=${CPU:-$(echo "$CORES" | awk '{print $3}')}
{ echo "== $(date -u) STAMP=$STAMP JOB=${SLURM_JOB_ID:-} NODES=$SLURM_JOB_NODELIST"
  echo "== dev=$DEV numa=$NUMA cpu_base=$CPU T=$T reps=$REPS cells=[$CELLS]"
  ls -la "$BIN" "$OLDBIN"; md5sum "$BIN" "$HERE/Experiments/hostknee_a2a.c"
  srun -w "${H[0]}" -N1 -n1 --overlap bash -c "ibv_devinfo -d $DEV | grep -E 'fw_ver|board_id'; lscpu | grep -E 'Model name'"
} > "$OUT/versions.txt" 2>&1
env | sort > "$OUT/env.txt"

CTRS=(out_of_buffer local_ack_timeout_err packet_seq_err req_cqe_error duplicate_request rnr_nak_retry_err implied_nak_seq_err req_remote_access_errors)
snap() {  # per-node hw_counters + port_xmit_data, all nodes
  for h in "${H[@]}"; do
    srun --overlap -w "$h" -N1 -n1 bash -c "
      { for c in ${CTRS[*]}; do echo -n \"\$c=\$(cat /sys/class/infiniband/$DEV/ports/1/hw_counters/\$c 2>/dev/null) \"; done
        echo \"port_xmit_data=\$(cat /sys/class/infiniband/$DEV/ports/1/counters/port_xmit_data 2>/dev/null)\"; }" > "$OUT/ctr_${h}_$1.txt" 2>/dev/null || true
  done
}
# err_delta <tag>: per node, sum of error-counter deltas (name=delta for nonzero) -> one string
err_delta() {
  local out=""
  for h in "${H[@]}"; do
    local pre="$OUT/ctr_${h}_$1_pre.txt" post="$OUT/ctr_${h}_$1_post.txt"; [[ -s $pre && -s $post ]] || continue
    local parts=""
    for c in "${CTRS[@]}"; do
      local a b; a=$(grep -oE "$c=[0-9]+" "$pre" | cut -d= -f2); b=$(grep -oE "$c=[0-9]+" "$post" | cut -d= -f2)
      [[ -n $a && -n $b && $b -ne $a ]] && parts="$parts $c=+$((b - a))"
    done
    [[ -n $parts ]] && out="$out $h:$parts;"
  done
  echo "${out:-0}"
}
# a2a_cell <tag> <arm> <Q> <K> <D> <rep>
a2a_cell() {
  local tag=$1 arm=$2 Q=$3 K=$4 D=$5 r=$6
  echo "-- $tag (arm=$arm Q=$Q K=$K drivers=$D T=$T rep=$r) $(date -u +%H:%M:%S)" >&2
  echo "### $tag" >> "$RAW"
  snap "${tag}_pre"
  local out; out=$( (timeout 300 $SRUN "$BIN" --dev "$DEV" --qps "$Q" --peers "$K" --drivers "$D" --threads "$T" --cpu "$CPU" 2>>"$RAW") )
  local rc=$?
  snap "${tag}_post"
  local val; val=$(grep -a "VALIDATE" "$RAW" | tail -n "$NPES" | grep -oE "mismatched=[0-9]+" | cut -d= -f2 | sort -rn | head -1)
  local ed; ed=$(err_delta "$tag")
  echo "$out" | grep "^hosta2a," | sed "s/\$/,$tag,$arm,$r,${val:-na},$rc,\"$ed\"/" >> "$CSV"
  local summ; summ=$(echo "$out" | grep "^hosta2a," | awk -F, '{v[NR]=$12} END{n=asort(v); if(n) printf "min=%.1f med=%.1f max=%.1f n=%d", v[1], v[int((n+1)/2)], v[n], n}')
  echo "   ${summ:-none} validate_bad=${val:-na} rc=$rc err=[$ed]" >&2
}

for S in $SCHED; do
case "$S" in
preflight)
  echo "===== preflight: K2 anchor (2 ranks, 1024 QPs, deep, T=$T)  $(date -u)" >&2
  echo "### pf_k2" >> "$RAW"
  out=$( (timeout 300 $SRUN2 "$OLDBIN" --dev "$DEV" --qps 1024 --threads "$T" --post-list 16 --inflight 8 --cpu "$CPU" 2>>"$RAW") | grep "^hostknee," | head -n 1)
  a=$(echo "$out" | awk -F, '{print $8+0}')
  echo "   anchor: $a M msg/s (k2_45374218 deep cq_per_thread T=8 @1024: 162.9)" >&2
  echo "$out" >> "$OUT/preflight.txt"
  if awk -v a="$a" 'BEGIN{exit !(a < 120)}'; then echo "!! PREFLIGHT FAILED" >&2; [[ ${PREFLIGHT_ABORT:-1} -eq 1 ]] && exit 3; else echo "   PREFLIGHT OK" >&2; fi ;;
uni)
  for REP in $(seq 1 "$REPS"); do echo "===== uni pass $REP  $(date -u)" >&2
    for C in $CELLS; do Q=${C%:*}; K=${C#*:}; a2a_cell "un_q${Q}_k${K}_p$REP" uni "$Q" "$K" 1 "$REP"; done; done ;;
all)
  for REP in $(seq 1 "$REPS"); do echo "===== all pass $REP  $(date -u)" >&2
    for C in $CELLS; do Q=${C%:*}; K=${C#*:}; a2a_cell "al_q${Q}_k${K}_p$REP" all "$Q" "$K" 0 "$REP"; done; done ;;
*) echo "!! unknown sched $S" >&2 ;;
esac
done
echo "===== k2a2a done -> $OUT  $(date -u)" >&2
