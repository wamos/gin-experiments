#!/usr/bin/env bash
# K5.1 on MareNostrum 5 (P-H100, NVSHMEM 3.4.5 DC path,
# CPU-assisted handler): what a per-WQE destination switch inside a DCI
# costs, with matched cells. Extends the 2026-09-03 smoke diagnostics
# (results/knee/smoke_45374218 diag_*) with repeats, DCT count, one-DCI cells,
# outstanding-work variation and the low-rate one-thread reference.
#
# Geometries (inside a 4-node x 4-GPU allocation):
#   G1  4 PEs on 4 nodes (one per node): every peer is a distinct remote NIC.
#   G2  8 PEs on 2 nodes (4 per node, cyclic): --cycle-stride 2 makes PE0's
#       two destinations PE1 and PE3 = two GPUs on one remote node; with
#       NVSHMEM_HCA_LIST=mlx5_0 both sit on one remote NIC (same LID), by
#       default on two remote NICs (smoke: 2.8 vs 3.3 M/PE per-op).
# Under --cycle-peers every PE drives (all-to-all among the PEs); K=1 is the
# fixed-destination reference within the same driver set.
# Arms:
#   sw    G1, 16 exclusive DCIs (= CTAs) x 256 threads: K=1; K=3 per-op;
#         K=3 with bursts of 1/4/16 iterations per destination (256/1024/4096
#         WQEs per destination per DCI); NUM_DCT 1/2/4/8; RC twins.
#   one   G1, ONE DCI (CTAS=1, NUM_DCI=1): 256 / 32 / 1 threads, K=1 vs K=3
#         per-op and bursts -- the 1-thread cell is the low-rate reference
#         to read against P-IB's 0.38 M ops/s per DCI.
#   nic   G2, same remote NIC vs two remote NICs, DC per-op / burst 1, RC twin.
# Preflight: stock RC=16 fixed-peer anchor on G1 (two even->odd pairs), gate
# 0.9 x 257.4, zero error-counter deltas.
set -uo pipefail
HERE="$(cd "$(dirname "$0")/../.." && pwd)"
NVENV=${NVENV:-env/nvshmem345_mn5.sh}
source "$HERE/$NVENV"
export NVSHMEM_DISABLE_P2P=1
STAMP=${STAMP:-$(date -u +%Y%m%dT%H%M%SZ)}
BIN=${BIN:-$HERE/Experiments/ibgda_bench_mn5c}   # mn5c: has --cycle-stride (mn5b does not)
DEV=${DEV:-mlx5_0}
REPS=${REPS:-3}
SCHED=${SCHED:-"preflight sw one nic"}
DCTS=${DCTS:-"1 2 4 8"}
PF_REF=${PF_REF:-257.4}; PF_MIN=${PF_MIN:-0.90}
H=( $(scontrol show hostnames "$SLURM_JOB_NODELIST") )
[[ ${#H[@]} -ge 4 ]] || { echo "need 4 nodes" >&2; exit 2; }
SRUN_G1="srun --mpi=pmi2 -N4 -n4 --ntasks-per-node=1 --gpus-per-task=1 --overlap --export=ALL"
SRUN_G2="srun --mpi=pmi2 -N2 -n8 --ntasks-per-node=4 --distribution=cyclic --gpus-per-task=1 --overlap --export=ALL -w ${H[0]},${H[1]}"

HDR="mode,host,transport,bytes,ctas,threads,iters,msgs,ms,mmps,gbps,p50_ns,p99_ns,pe,\
sm_mhz,min_ns,p10_ns,p90_ns,p999_ns,max_ns,mean_ns,p50_first_ns,bg_ctas,bg_mmps,\
bg_win_mmps,bg_peer_win_mmps,producers_per_queue,queues,queue_slots"
EXTRA="tag,arm,geom,tr,num_dct,num_dci,ctas_cfg,threads_cfg,peers,burst,stride,hca,rep,handler,dci_line,validate_bad,rcode,cell_s,xmit_bpm,err_delta"
OUT="$HERE/results/knee_review/$STAMP"; mkdir -p "$OUT"
CSV="$OUT/k51_rate.csv"; echo "$HDR,$EXTRA" > "$CSV"
{ echo "== $(date -u) STAMP=$STAMP JOB=${SLURM_JOB_ID:-} NODES=$SLURM_JOB_NODELIST"
  echo "== sched=[$SCHED] reps=$REPS dcts=[$DCTS] bin=$BIN nvenv=$NVENV"
  md5sum "$BIN"
  echo "NVSHMEM: $(strings $NVSHMEM_HOME/lib/libnvshmem_host.so | grep -m1 -E '^3\.[0-9]+\.[0-9]+')"
  srun --overlap -w "${H[0]}" -N1 -n1 bash -c "nvidia-smi --query-gpu=name,driver_version --format=csv,noheader | head -1; ibv_devinfo -d $DEV | grep -E 'fw_ver|board_id'" 2>&1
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
  for c in "${CTRS[@]}"; do
    local a b; a=$(grep -oE "$c=[0-9]+" "$pre" | cut -d= -f2); b=$(grep -oE "$c=[0-9]+" "$post" | cut -d= -f2)
    [[ -n $a && -n $b ]] && err=$(( err + b - a ))
  done
  echo "$(( (xb - xa) * 4 )) $err"
}

# cell <tag> <arm> <geom G1|G2> <tr dc|rc> <num_dct> <ctas> <threads> <peers> <burst> <stride> <hca ''|mlx5_0> <rep> <iters>
cell() {
  local tag=$1 arm=$2 geom=$3 tr=$4 dct=$5 ctas=$6 thr=$7 K=$8 burst=$9 stride=${10} hca=${11} rep=${12} iters=${13}
  local raw="$OUT/raw_${tag}.log"
  local envs
  if [[ $tr == dc ]]; then
    envs="NVSHMEM_IBGDA_NUM_RC_PER_PE=0 NVSHMEM_IBGDA_DCI_MAP_BY=cta NVSHMEM_IBGDA_NUM_SHARED_DCI=0 NVSHMEM_IBGDA_NUM_DCT=$dct NVSHMEM_IBGDA_NUM_DCI=$ctas"
  else
    envs="NVSHMEM_IBGDA_NUM_RC_PER_PE=16 NVSHMEM_IBGDA_RC_MAP_BY=cta"
  fi
  [[ -n $hca ]] && envs="$envs NVSHMEM_HCA_LIST=$hca"
  local srun; [[ $geom == G1 ]] && srun=$SRUN_G1 || srun=$SRUN_G2
  local cyc=(); (( K > 0 )) && cyc=(--cycle-peers "$K" --cycle-burst "$burst" --cycle-stride "$stride")
  echo "-- $tag (arm=$arm $geom $tr dct=$dct dci/ctas=$ctas thr=$thr K=$K burst=$burst stride=$stride hca=${hca:-default} rep=$rep iters=$iters) $(date -u +%H:%M:%S)" >&2
  snap "${tag}_pre"; local t0=$SECONDS
  ( for e in $envs; do export "$e"; done
    timeout ${CELL_TIMEOUT:-600} $srun "$BIN" --mode msgrate --bytes 8 --iters "$iters" --ctas "$ctas" --threads "$thr" "${cyc[@]}" --boost-ms 200 ) > "$raw" 2>&1
  local rcode=$?; local cell_s=$(( SECONDS - t0 ))
  snap "${tag}_post"
  local hline; hline=$(grep -m1 -oE "NIC handler will be [A-Za-z_ ]+ backend" "$raw" | sed 's/NIC handler will be //; s/ backend//; s/ /_/g')
  local dci; dci=$(grep -m1 -oE "Creating [0-9]+ DCI QPs \(shared: [0-9]+, exclusive: [0-9]+\)" "$raw" | sed 's/Creating //; s/ DCI QPs (shared: /dci_shared/; s/, exclusive: /_excl/; s/)//')
  local val; val=$(grep -hoE "mismatched=[0-9]+" "$raw" | grep -oE "[0-9]+" | sort -rn | head -1)
  local rows; rows=$(grep -hE "^msgrate," "$raw")
  local msgs; msgs=$(echo "$rows" | awk -F, '$2=="'"${H[0]}"'"{s+=$8} END{print s+0}')
  local d; d=$(ctr_delta "$tag"); local xb=${d% *} ed=${d#* }
  local bpm=na; [[ $xb != na && $msgs -gt 0 ]] 2>/dev/null && bpm=$(awk -v x="$xb" -v m="$msgs" 'BEGIN{printf "%.1f", x/m}')
  [[ -n $rows ]] && echo "$rows" | sed "s/\$/,$tag,$arm,$geom,$tr,$dct,$ctas,$ctas,$thr,$K,$burst,$stride,${hca:-default},$rep,${hline:-none},${dci:-none},${val:-na},$rcode,$cell_s,$bpm,$ed/" >> "$CSV"
  local summ; summ=$(echo "$rows" | awk -F, '{v[NR]=$10} END{n=asort(v); if(n) printf "min=%.2f med=%.2f max=%.2f n=%d", v[1], v[int((n+1)/2)], v[n], n}')
  echo "   ${summ:-none} handler=${hline:-none} dci=${dci:-none} validate_bad=${val:-na} rc=$rcode ${cell_s}s wire=${bpm}B/msg err=$ed" >&2
  [[ $rcode -ne 0 ]] && echo "   !! rc=$rcode for $tag" >&2
  gzip -f "$raw"; return 0
}

for S in $SCHED; do
case "$S" in
preflight)
  echo "===== preflight: node test (G1 stock RC anchor)  $(date -u)" >&2
  for r in 0 1; do cell "pf_rc16_p$r" pf_anchor G1 rc 2 16 256 0 0 1 "" $r 4000; done
  mn=$(awk -F, '$(NF-18)=="pf_anchor"{if(m==""||$10+0<m+0)m=$10} END{print m+0}' "$CSV")
  errs=$(awk -F, '$(NF-18)=="pf_anchor"{e+=$NF} END{print e+0}' "$CSV")
  echo "   preflight: min over pairs/reps $mn (ref $PF_REF), err_delta_sum=$errs" >&2
  if awk -v a="$mn" -v r="$PF_REF" -v m="$PF_MIN" -v e="$errs" 'BEGIN{exit !(a < r*m || e != 0)}'; then
    echo "!! PREFLIGHT FAILED" >&2; [[ ${PREFLIGHT_ABORT:-1} -eq 1 ]] && exit 3
  else echo "   PREFLIGHT OK" >&2; fi ;;
sw)
  for REP in $(seq 1 "$REPS"); do
    echo "===== sw pass $REP  $(date -u)" >&2
    for D in $DCTS; do
      cell "sw_dc_dct${D}_k1_p$REP"   sw G1 dc "$D" 16 256 1 0 1 "" $REP 2000
      cell "sw_dc_dct${D}_k3_p$REP"   sw G1 dc "$D" 16 256 3 0 1 "" $REP 2000
      for B in 1 4 16; do cell "sw_dc_dct${D}_k3_b${B}_p$REP" sw G1 dc "$D" 16 256 3 "$B" 1 "" $REP 2000; done
    done
    cell "sw_rc_k1_p$REP"    sw G1 rc 2 16 256 1 0 1 "" $REP 2000
    cell "sw_rc_k3_p$REP"    sw G1 rc 2 16 256 3 0 1 "" $REP 2000
    cell "sw_rc_k3_b1_p$REP" sw G1 rc 2 16 256 3 1 1 "" $REP 2000
  done ;;
one)
  for REP in $(seq 1 "$REPS"); do
    echo "===== one DCI pass $REP  $(date -u)" >&2
    cell "one_t256_k1_p$REP"    one G1 dc 2 1 256 1 0 1 "" $REP 8000
    cell "one_t256_k3_p$REP"    one G1 dc 2 1 256 3 0 1 "" $REP 8000
    cell "one_t256_k3_b1_p$REP" one G1 dc 2 1 256 3 1 1 "" $REP 8000
    cell "one_t256_k3_b16_p$REP" one G1 dc 2 1 256 3 16 1 "" $REP 8000
    cell "one_t32_k1_p$REP"     one G1 dc 2 1 32 1 0 1 "" $REP 50000
    cell "one_t32_k3_p$REP"     one G1 dc 2 1 32 3 0 1 "" $REP 50000
    cell "one_t1_k1_p$REP"      one G1 dc 2 1 1 1 0 1 "" $REP 200000
    cell "one_t1_k3_p$REP"      one G1 dc 2 1 1 3 0 1 "" $REP 200000
    cell "one_rc_t256_k3_p$REP" one G1 rc 2 1 256 3 0 1 "" $REP 8000
    cell "one_rc_t1_k3_p$REP"   one G1 rc 2 1 1 3 0 1 "" $REP 200000
  done ;;
nic)
  for REP in 1 2; do
    echo "===== same-NIC vs two-NIC (G2) pass $REP  $(date -u)" >&2
    for HCA in mlx5_0 ""; do
      n=${HCA:-two}; [[ $HCA == mlx5_0 ]] && n=same
      cell "nic_${n}_dc_k1_p$REP"    nic G2 dc 2 16 256 1 0 2 "$HCA" $REP 2000
      cell "nic_${n}_dc_k2_p$REP"    nic G2 dc 2 16 256 2 0 2 "$HCA" $REP 2000
      cell "nic_${n}_dc_k2_b1_p$REP" nic G2 dc 2 16 256 2 1 2 "$HCA" $REP 2000
      cell "nic_${n}_rc_k2_p$REP"    nic G2 rc 2 16 256 2 0 2 "$HCA" $REP 2000
    done
  done ;;
*) echo "!! unknown sched $S" >&2 ;;
esac
done
echo "===== k51 done -> $OUT  $(date -u)" >&2
