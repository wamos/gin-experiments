#!/usr/bin/env bash
# The K4 geometry through NCCL's GIN proxy backend
# (NCCL 2.31.2, NCCL_GIN_TYPE=2: host proxy threads post WQEs from host
# rings, payload in GPU memory) -- a second GPU-initiated library for the
# "sends and serves" knee. gin_bench msgrate with --cycle-peers K (put i of
# thread g -> ring successor 1 + (i+g) % K, ibgda_bench's per-op pattern) and
# --drivers D (1: one sender, receivers idle; 0: every rank drives).
# Active connections per NIC per direction = contexts x K (GIN: one QP per
# peer per context). NPES ranks on NPES nodes, one GPU + NIC each.
# Preflight: 2-rank fixed-peer msgrate at contexts=16 (the proxy's own
# ceiling on this platform is recorded, no external reference exists) and
# the engagement line "ginType=2" on every rank; error counters per cell.
set -uo pipefail
HERE="$(cd "$(dirname "$0")/../.." && pwd)"
STAMP=${STAMP:-$(date -u +%Y%m%dT%H%M%SZ)}
NPES=${NPES:-8}
DEV=${DEV:-mlx5_0}
CTAS=${CTAS:-16}; THREADS=${THREADS:-256}
ITERS=${ITERS:-4000}
REPS=${REPS:-2}
CELLS=${CELLS:-"16:1 16:3 32:3 64:3 128:3 32:7 64:7 128:7 256:7"}   # contexts:peers
SCHED=${SCHED:-"preflight uni all"}
PROXY_T=${PROXY_T:-8}
QDEPTH=${QDEPTH:-1024}
NCCL_HOME=${NCCL_HOME:-$HOME/Code/nccl-2.31.2/build}
OMPI=${OMPI:-/gpfs/apps/MN5/ACC/OPENMPI/4.1.5-UCX1.16.0/GCC}
UCXL=${UCXL:-/gpfs/apps/MN5/ACC/UCX/1.16.0/lib}
export LD_LIBRARY_PATH=$NCCL_HOME/lib:$OMPI/lib:/apps/ACC/CUDA/13.2/lib64:$UCXL${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}
export NCCL_GIN_TYPE=2 NCCL_GIN_PROXY_NTHREADS=$PROXY_T NCCL_DEBUG=INFO NCCL_DEBUG_SUBSYS=INIT,NET
export OMPI_MCA_coll_hcoll_enable=0 NCCL_IB_HCA=$DEV NCCL_NET_GDR_LEVEL=SYS
BIN=${BIN:-$HERE/Experiments/gin_bench_231_mn5}
H=( $(scontrol show hostnames "$SLURM_JOB_NODELIST") )
[[ ${#H[@]} -ge $NPES ]] || { echo "need $NPES nodes" >&2; exit 2; }
SRUN="srun --mpi=pmi2 -N$NPES -n$NPES --ntasks-per-node=1 --gpus-per-task=1 -c 20 --overlap --export=ALL"
SRUN2="srun --mpi=pmi2 -N2 -n2 --ntasks-per-node=1 --gpus-per-task=1 -c 20 --overlap --export=ALL -w ${H[0]},${H[1]}"
HDR="mode,host,transport,bytes,ctas,threads,iters,msgs,ms,mmps,gbps,p50_ns,p99_ns,pe,\
sm_mhz,min_ns,p10_ns,p90_ns,p999_ns,max_ns,mean_ns,p50_first_ns,bg_ctas,bg_mmps,\
bg_win_mmps,bg_peer_win_mmps,producers_per_queue,queues,queue_slots"
EXTRA="tag,arm,contexts,peers,drivers,ctas_cfg,threads_cfg,proxy_threads,qdepth,rep,gintype,validate_bad,rcode,cell_s,xmit_bpm,err_delta"
OUT="$HERE/results/knee_review/$STAMP"; mkdir -p "$OUT"
CSV="$OUT/k4gin_rate.csv"; echo "$HDR,$EXTRA" > "$CSV"
{ echo "== $(date -u) STAMP=$STAMP JOB=${SLURM_JOB_ID:-} NODES=$SLURM_JOB_NODELIST"
  echo "== npes=$NPES cells=[$CELLS] ctas=$CTAS threads=$THREADS iters=$ITERS proxy_threads=$PROXY_T qdepth=$QDEPTH reps=$REPS"
  md5sum "$BIN" "$HERE/Experiments/gin_bench.cu"; ls -la "$NCCL_HOME/lib/libnccl.so"*
  srun --overlap -w "${H[0]}" -N1 -n1 bash -c "nvidia-smi --query-gpu=name,driver_version --format=csv,noheader | head -1; ibv_devinfo -d $DEV | grep -E 'fw_ver|board_id'"
} > "$OUT/versions.txt" 2>&1
env | sort > "$OUT/env.txt"
CTRS=(out_of_buffer local_ack_timeout_err packet_seq_err req_cqe_error duplicate_request rnr_nak_retry_err)
snap() {
  for h in "${H[@]}"; do
    srun --overlap -w "$h" -N1 -n1 bash -c "
      { for c in ${CTRS[*]}; do echo -n \"\$c=\$(cat /sys/class/infiniband/$DEV/ports/1/hw_counters/\$c 2>/dev/null) \"; done
        echo \"port_xmit_data=\$(cat /sys/class/infiniband/$DEV/ports/1/counters/port_xmit_data 2>/dev/null)\"; }" > "$OUT/ctr_${h}_$1.txt" 2>/dev/null || true
  done
}
ctr_delta() {
  local pre="$OUT/ctr_${H[0]}_$1_pre.txt" post="$OUT/ctr_${H[0]}_$1_post.txt"
  [[ -s $pre && -s $post ]] || { echo "na na"; return; }
  local xa xb; xa=$(grep -oE "port_xmit_data=[0-9]+" "$pre" | cut -d= -f2); xb=$(grep -oE "port_xmit_data=[0-9]+" "$post" | cut -d= -f2)
  local err=0
  for c in "${CTRS[@]}"; do local a b; a=$(grep -oE "$c=[0-9]+" "$pre" | cut -d= -f2); b=$(grep -oE "$c=[0-9]+" "$post" | cut -d= -f2); [[ -n $a && -n $b ]] && err=$(( err + b - a )); done
  echo "$(( (xb - xa) * 4 )) $err"
}
# cell <tag> <arm> <srun> <contexts> <peers> <drivers> <rep>
cell() {
  local tag=$1 arm=$2 srun=$3 C=$4 K=$5 D=$6 r=$7
  local raw="$OUT/raw_${tag}.log"
  echo "-- $tag (arm=$arm contexts=$C peers=$K drivers=$D grid=${CTAS}x${THREADS} rep=$r) $(date -u +%H:%M:%S)" >&2
  snap "${tag}_pre"; local t0=$SECONDS
  local cyc=(); (( K > 0 )) && cyc=(--cycle-peers "$K" --drivers "$D")
  ( timeout ${CELL_TIMEOUT:-600} $srun "$BIN" --mode msgrate --bytes 8 --iters "$ITERS" --ctas "$CTAS" --threads "$THREADS" \
      --contexts "$C" --disc 1 --queue-depth "$QDEPTH" "${cyc[@]}" --boost-ms 200 ) > "$raw" 2>&1
  local rc=$?; local cell_s=$(( SECONDS - t0 ))
  snap "${tag}_post"
  local gt; gt=$(grep -oE "ginType=[0-9]+" "$raw" | sort | uniq -c | awk '{printf "%s x%d;", $2, $1}')
  local val; val=$(grep -hoE "mismatched=[0-9]+" "$raw" | grep -oE "[0-9]+" | sort -rn | head -1)
  local rows; rows=$(grep -hE "^gin_msgrate" "$raw")
  local msgs; msgs=$(echo "$rows" | awk -F, '$2=="'"${H[0]}"'"{s+=$8} END{print s+0}')
  local d; d=$(ctr_delta "$tag"); local xb=${d% *} ed=${d#* }
  local bpm=na; [[ $xb != na && $msgs -gt 0 ]] 2>/dev/null && bpm=$(awk -v x="$xb" -v m="$msgs" 'BEGIN{printf "%.1f", x/m}')
  [[ -n $rows ]] && echo "$rows" | sed "s/\$/,$tag,$arm,$C,$K,$D,$CTAS,$THREADS,$PROXY_T,$QDEPTH,$r,${gt:-none},${val:-na},$rc,$cell_s,$bpm,$ed/" >> "$CSV"
  local summ; summ=$(echo "$rows" | awk -F, '{v[NR]=$10} END{n=asort(v); if(n) printf "min=%.1f med=%.1f max=%.1f n=%d", v[1], v[int((n+1)/2)], v[n], n}')
  echo "   ${summ:-none} gintype=[${gt:-none}] validate_bad=${val:-na} rc=$rc ${cell_s}s wire=${bpm}B/msg err=$ed" >&2
  [[ $rc -ne 0 ]] && { echo "   !! rc=$rc for $tag" >&2; grep -aE "NCCL WARN|gin_bench\] NCCL|Abort|error" "$raw" | head -4 >&2; }
  gzip -f "$raw"; return 0
}
for S in $SCHED; do
case "$S" in
preflight)
  echo "===== preflight: 2-rank fixed peer, contexts 16  $(date -u)" >&2
  cell pf_c16_p0 pf_anchor "$SRUN2" 16 0 -1 0
  cell pf_c16_p1 pf_anchor "$SRUN2" 16 0 -1 1
  bad=$(awk -F, '$(NF-4)!="0" && $(NF-4)!="na"{b++} $(NF-3)!="0"{b++} END{print b+0}' "$CSV")
  gt=$(grep -c "ginType=2" "$OUT"/raw_pf_c16_p0.log* 2>/dev/null || zcat "$OUT"/raw_pf_c16_p0.log.gz | grep -c "ginType=2")
  echo "   preflight: ginType=2 ranks=$gt, bad cells=$bad" >&2
  if [[ $bad != 0 || $gt -lt 2 ]]; then echo "!! PREFLIGHT FAILED" >&2; [[ ${PREFLIGHT_ABORT:-1} -eq 1 ]] && exit 3; else echo "   PREFLIGHT OK" >&2; fi ;;
uni)
  for REP in $(seq 1 "$REPS"); do echo "===== uni pass $REP  $(date -u)" >&2
    for C in $CELLS; do ctx=${C%:*}; K=${C#*:}; cell "un_c${ctx}_k${K}_p$REP" uni "$SRUN" "$ctx" "$K" 1 "$REP"; done; done ;;
all)
  for REP in $(seq 1 "$REPS"); do echo "===== all pass $REP  $(date -u)" >&2
    for C in $CELLS; do ctx=${C%:*}; K=${C#*:}; cell "al_c${ctx}_k${K}_p$REP" all "$SRUN" "$ctx" "$K" 0 "$REP"; done; done ;;
*) echo "!! unknown sched $S" >&2 ;;
esac
done
echo "===== k4gin done -> $OUT  $(date -u)" >&2
