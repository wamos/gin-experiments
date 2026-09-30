#!/usr/bin/env bash
# K1 / K3 / K4a on MareNostrum 5: the stage-3 destination-cycling
# series (run_icm_mn5_stage3.sh: series A subset + series C wall reference)
# repeated under configurations that each move ONE variable. Arms:
#
#   base       stage-3 configuration: RC=CTAS=16, rings in GPU memory, CPU
#              handler, destination stepped per operation per thread. In-job
#              anchor for every other arm (stage 3 has three passes of it).
#   hostmem    K1: NVSHMEM_IBGDA_FORCE_NIC_BUF_MEMTYPE=hostmem. Same kernel,
#              same cycling, same one-CQ-per-QP topology, same number of NIC
#              control objects; only WQ/CQ/DBR residency moves to host memory.
#              Engagement line "NIC buffer will be on host memory". Its
#              sender ceiling is ~2.3x lower (smoke: 50-62 vs 113-140 M/PE),
#              so at RC=16 the 1/ctx branch (~125 x 1350/ctx M/PE) stays
#              below it until ~2,800 ctx -- hence the *32 arms below.
#   base32 / hostmem32   RC=CTAS=32 (stage-3 series B validated this at 1,024
#              ctx within 1.4%): reaches 4,064 active ctx/NIC at npes=128,
#              where the base law predicts ~41 M/PE, well under hostmem's ceiling.
#   base_b1    access-pattern control on the GPU path: --cycle-burst 1 = the
#              CTA holds one destination for a whole iteration (256 WQEs per
#              queue visit, __syncthreads per iteration) instead of one WQE
#              per visit. Same active set as base; only the visit depth moves.
#   base_b16   burst of 16 iterations (4,096 WQEs per visit), a few cells.
#   dc         K3 as written: NUM_RC_PER_PE=0, one exclusive DCI per CTA,
#              per-op destination stepping. On this platform a DCI that changes
#              destination NIC per WQE pays ~5-8 us per switch (smoke: 2.9 M/PE
#              at any K, = 16 DCIs / ~5.5 us), so only three cells document it.
#   dc_b1 / dc_b16   DC with burst cycling (smoke: 110 / 126 M/PE vs RC 140):
#              the DC arm that can actually carry load; compared to base_b1.
#   depth512 / depth2048   K4a: NVSHMEM_QP_DEPTH halved / doubled (default
#              1024), a few cells; moves per-queue translation footprint only.
#   hostmem_b1 residency x access pattern, a few cells.
#
# Geometry inherited from stage 3: npes=128 at 4 PEs/node (32 nodes),
# NVSHMEM_DISABLE_P2P=1, cycle_peers K -> active contexts per NIC = RC x K on
# the RC arms, 8 B, 2000 iters, one symmetric-heap MR, series C (K=2) at the
# start of every arm pass. Binary: ibgda_bench_mn5b (2026-09-03 build of
# Experiments/ibgda_bench.cu with --cycle-burst; base reproduces the Aug-6
# binary within 1% in the smoke run).
#
# Usage (inside an sbatch/salloc with >= NPES/4 nodes x 4 GPUs):
#   [STAMP=...] [NPES=128] [SCHED=full|smoke] scripts/knee/run_knee_mn5.sh
set -uo pipefail
HERE="$(cd "$(dirname "$0")/../.." && pwd)"
NVENV=${NVENV:-env/nvshmem345_mn5.sh}
source "$HERE/$NVENV"
export NVSHMEM_DISABLE_P2P=1
STAMP=${STAMP:-$(date -u +%Y%m%dT%H%M%SZ)}
BIN=${BIN:-$HERE/Experiments/ibgda_bench_mn5b}
IBDEVS=(mlx5_0 mlx5_1 mlx5_4 mlx5_5)
NPES=${NPES:-128}
ITERS=${ITERS:-2000}
SCHED=${SCHED:-full}
A_KS=${A_KS:-"40 48 56 64 72 80 88 96 112 127"}
LAT_KS=${LAT_KS:-"40 56 64 72 80 88 96 112 127"}
KS32=${KS32:-"64 96 112 127"}
FEW_KS=${FEW_KS:-"64 96 127"}
NUM_DCT=${NUM_DCT:-2}
NNODES=$(scontrol show hostnames "$SLURM_JOB_NODELIST" | wc -l)

if (( NPES > NNODES * 4 )); then
  echo "!! npes=$NPES needs $(( (NPES + 3) / 4 )) nodes, have $NNODES" >&2; exit 1
fi
if (( NPES % 4 != 0 )); then
  echo "!! npes=$NPES must be a multiple of 4 (NVSHMEM needs equal PEs/node)" >&2; exit 1
fi

HDR="mode,host,transport,bytes,ctas,threads,iters,msgs,ms,mmps,gbps,p50_ns,p99_ns,pe,\
sm_mhz,min_ns,p10_ns,p90_ns,p999_ns,max_ns,mean_ns,p50_first_ns,bg_ctas,bg_mmps"
EXTRA="tag,arm,npes,rc_per_pe,cycle_peers,ctas_cfg,burst,qp_depth,rep,handler,nicbuf,dci_line,validate_bad,rcode,cell_s,num_dct"

OUT="$HERE/results/knee/$STAMP"; mkdir -p "$OUT"
{ echo "== $(date -u) STAMP=$STAMP JOB=${SLURM_JOB_ID:-} NODES=$SLURM_JOB_NODELIST"
  echo "== npes=$NPES sched=$SCHED iters=$ITERS A_KS=[$A_KS] LAT_KS=[$LAT_KS] KS32=[$KS32] FEW_KS=[$FEW_KS] num_dct=$NUM_DCT"
  echo "== bin=$BIN nvenv=$NVENV"
  nvidia-smi --query-gpu=name,driver_version --format=csv,noheader | head -1
  ibv_devinfo -d mlx5_0 | grep -E "fw_ver|board_id"
  ls -la "$BIN"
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

# Arm attributes. arm_env prints the NVSHMEM exports; arm_rc the RC count
# (0 = DC); arm_ctas the CTA count (= RC or DCI count, one private queue per
# CTA); arm_burst the --cycle-burst value; arm_depth the QP depth recorded.
RCENV="NVSHMEM_IBGDA_RC_MAP_BY=cta"
dcenv() { echo "NVSHMEM_IBGDA_NUM_RC_PER_PE=0 NVSHMEM_IBGDA_DCI_MAP_BY=cta NVSHMEM_IBGDA_NUM_SHARED_DCI=0 NVSHMEM_IBGDA_NUM_DCT=$NUM_DCT"; }
arm_env() {
  case "$1" in
    base|base_b1|base_b16) echo "NVSHMEM_IBGDA_NUM_RC_PER_PE=$(arm_rc "$1") $RCENV" ;;
    hostmem|hostmem_b1)    echo "NVSHMEM_IBGDA_NUM_RC_PER_PE=$(arm_rc "$1") $RCENV NVSHMEM_IBGDA_FORCE_NIC_BUF_MEMTYPE=hostmem" ;;
    base32)                echo "NVSHMEM_IBGDA_NUM_RC_PER_PE=$(arm_rc "$1") $RCENV" ;;
    hostmem32)             echo "NVSHMEM_IBGDA_NUM_RC_PER_PE=$(arm_rc "$1") $RCENV NVSHMEM_IBGDA_FORCE_NIC_BUF_MEMTYPE=hostmem" ;;
    dc|dc_b1|dc_b16)       echo "$(dcenv) NVSHMEM_IBGDA_NUM_DCI=$(arm_ctas "$1")" ;;
    depth*)                echo "NVSHMEM_IBGDA_NUM_RC_PER_PE=$(arm_rc "$1") $RCENV NVSHMEM_QP_DEPTH=${1#depth}" ;;
    *) echo "!! unknown arm $1" >&2; return 1 ;;
  esac
}
# CUR_RC (set by the rcsweep schedule) overrides the per-arm RC/CTAS: contexts
# are then raised at constant fan-out (stage-3 series B), RC = CTAS = CUR_RC.
CUR_RC=""
arm_rc()    { case "$1" in dc*) echo 0 ;; base32|hostmem32) echo "${CUR_RC:-32}" ;; *) echo "${CUR_RC:-16}" ;; esac; }
arm_ctas()  { case "$1" in base32|hostmem32) echo "${CUR_RC:-32}" ;; *) echo "${CUR_RC:-16}" ;; esac; }
arm_burst() { case "$1" in *_b1) echo 1 ;; *_b16) echo 16 ;; *) echo 0 ;; esac; }
arm_depth() { case "$1" in depth*) echo "${1#depth}" ;; *) echo "${NVSHMEM_QP_DEPTH:-1024}" ;; esac; }

# run_point <csv> <tag> <arm> <cycle> <rep> <extra bench args...>
run_point() {
  local csv=$1 tag=$2 arm=$3 cyc=$4 rep=$5; shift 5
  local nodes=$(( NPES < NNODES ? NPES : NNODES ))
  local tpn=$(( (NPES + nodes - 1) / nodes ))
  local raw="$OUT/raw_${tag}.log"
  local rc; rc=$(arm_rc "$arm"); local depth; depth=$(arm_depth "$arm")
  local ctas; ctas=$(arm_ctas "$arm"); local burst; burst=$(arm_burst "$arm")
  local envs; envs=$(arm_env "$arm") || return 0
  echo "-- $tag (arm=$arm npes=$NPES nodes=$nodes tpn=$tpn rc=$rc cycle=$cyc ctas=$ctas burst=$burst depth=$depth ctx=$(( rc * cyc ))) $(date -u +%H:%M:%S)" >&2
  snap "${tag}_pre"
  local t0=$SECONDS
  local tmo=900; [[ $csv == "$CSV_L" ]] && tmo=${LAT_TIMEOUT:-360}
  ( for e in $envs; do export "$e"; done
    timeout $tmo srun --mpi=pmi2 -N "$nodes" -n "$NPES" --ntasks-per-node="$tpn" \
      --distribution=cyclic --gpus-per-task=1 --overlap --export=ALL \
      "$BIN" "$@" --ctas "$ctas" --cycle-burst "$burst" ) > "$raw" 2>&1
  local rcode=$?
  local cell_s=$(( SECONDS - t0 ))
  snap "${tag}_post"
  local hline; hline=$(grep -m1 -oE "NIC handler will be [A-Za-z_ ]+ backend" "$raw" \
                       | sed 's/NIC handler will be //; s/ backend//; s/ /_/g')
  local nicbuf; nicbuf=$(grep -m1 -oE "NIC buffer will be on [A-Za-z]+ memory" "$raw" \
                       | sed 's/NIC buffer will be on //; s/ memory//')
  local dci; dci=$(grep -m1 -oE "Creating [0-9]+ DCI QPs \(shared: [0-9]+, exclusive: [0-9]+\)" "$raw" \
                       | sed 's/Creating //; s/ DCI QPs (shared: /dci_shared/; s/, exclusive: /_excl/; s/)//')
  local val; val=$(grep -hoE "mismatched=[0-9]+" "$raw" | grep -oE "[0-9]+" | sort -rn | head -1)
  grep -hE "^(msgrate|latload)," "$raw" \
    | sed "s/\$/,$tag,$arm,$NPES,$rc,$cyc,$ctas,$burst,$depth,$rep,${hline:-none},${nicbuf:-none},${dci:-none},${val:-na},$rcode,$cell_s,$NUM_DCT/" >> "$csv"
  # per-PE spread of the cell (msgrate M/s or bg M/s): one degraded node or
  # link gates every sender under all-to-all cycling (job 45375994: a node with
  # a 30 Gb/s uplink cut every cycling cell to 10-30 % of the wall while the
  # 2-peer control barely moved), so print it in the run log.
  local spread; spread=$(grep -hE "^(msgrate|latload)," "$raw" | awk -F, '{v=($1=="msgrate")?$10:$24; h=$2; print v, h, $14}' \
    | sort -n | awk '{a[NR]=$1; b[NR]=$2":"$3} END{if(NR) printf "min=%.1f(%s) p10=%.1f med=%.1f max=%.1f", a[1], b[1], a[int(NR*0.1)+1], a[int(NR/2)+1], a[NR]}')
  echo "   handler=${hline:-none} nicbuf=${nicbuf:-none} dci=${dci:-none} validate_bad=${val:-na} rc=$rcode ${cell_s}s perPE[$spread]" >&2
  [[ $rcode -ne 0 ]] && echo "   !! rc=$rcode for $tag" >&2
  [[ $rcode -eq 124 ]] && TIMED_OUT[$arm]=1
  return 0
}
declare -A TIMED_OUT

rate_point() {  # rate_point <tag> <arm> <cycle> <rep>
  run_point "$CSV_R" "$@" \
    --mode msgrate --bytes 8 --iters "$ITERS" --threads 256 \
    --cycle-peers "$3" --boost-ms 200
}
lat_point() {   # lat_point <tag> <arm> <cycle> <rep>  (bg CTAs = arm CTAs)
  run_point "$CSV_L" "$@" \
    --mode latload --bytes 8 --iters "$ITERS" --bg-ctas "$(arm_ctas "$2")" \
    --cycle-peers "$3" --peer-xor --boost-ms 200
}
# series <arm> <rep> <ks...>: series-C control then the listed K cells
series() { local arm=$1 rep=$2; shift 2
  rate_point "k_${arm}_c_k2_p${rep}" "$arm" 2 "$rep"
  for K in "$@"; do rate_point "k_${arm}_a_k${K}_p${rep}" "$arm" "$K" "$rep"; done; }
lseries() { local arm=$1 rep=$2; shift 2   # stops after a timed-out cell
  lat_point "l_${arm}_c_k2_p${rep}" "$arm" 2 "$rep"
  for K in "$@"; do
    [[ -n ${TIMED_OUT[$arm]:-} ]] && { echo "   !! skipping rest of lat arm $arm after timeout" >&2; return 0; }
    lat_point "l_${arm}_a_k${K}_p${rep}" "$arm" "$K" "$rep"; done; }

CSV_R="$OUT/knee_rate.csv";  echo "$HDR,$EXTRA" > "$CSV_R"
CSV_L="$OUT/knee_lat.csv";   echo "$HDR,$EXTRA" > "$CSV_L"

case "$SCHED" in
smoke)  # 2 nodes, NPES=8: every arm once, K=7 (max), engagement check
  for ARM in base hostmem base_b1 dc dc_b1 base32 hostmem32 depth512 depth2048; do
    series "$ARM" 1 7; done
  lseries hostmem 1 7; lseries dc_b1 1 7 ;;
full)
  # Preflight: the stage-3 path at K=2 and K=40 must agree within ~15 % (stage
  # 3: 640 ctx = 108 % of the wall). If they do not, the node set has a
  # degraded link and every cycling cell below is throttled by it: cancel,
  # exclude the slowest hosts (see perPE min above) and resubmit.
  echo "===== preflight  $(date -u)" >&2
  series base 0 40
  # Same K=40 cell with the stage-3 binary (Aug 6 build): separates "this
  # build" from "this fabric" when the preflight fails.
  OLDBIN=${OLDBIN:-$HERE/Experiments/ibgda_bench_mn5}
  if [[ -x $OLDBIN ]]; then
    SAVEBIN=$BIN; BIN=$OLDBIN
    rate_point "k_baseold_a_k40_p0" base 40 0
    BIN=$SAVEBIN
    pfo=$(awk -F, -v a="k_base_c_k2_p0" -v b="k_baseold_a_k40_p0" '$25==a{sa+=$10;na++} $25==b{sb+=$10;nb++} END{if(na&&nb) printf "%.2f", (sb/nb)/(sa/na)}' "$CSV_R")
    echo "   preflight (stage-3 binary): K=40 / K=2 = ${pfo:-na}" >&2
  fi
  pf=$(awk -F, -v a="k_base_c_k2_p0" -v b="k_base_a_k40_p0" '$25==a{sa+=$10;na++} $25==b{sb+=$10;nb++} END{if(na&&nb) printf "%.2f", (sb/nb)/(sa/na)}' "$CSV_R")
  echo "   preflight: K=40 / K=2 = ${pf:-na} (stage 3: ~1.08)" >&2
  if [[ -n $pf ]] && awk -v p="$pf" 'BEGIN{exit !(p < 0.7)}'; then
    echo "!! PREFLIGHT FAILED: cycling cell at ${pf} of the control -- degraded node/link in this allocation; see perPE min hosts above" >&2
    [[ ${PREFLIGHT_ABORT:-1} -eq 1 ]] && { echo "!! aborting (PREFLIGHT_ABORT=0 to continue anyway)" >&2; exit 3; }
  fi
  echo "===== pass 1 (core)  $(date -u)" >&2
  series base      1 $A_KS
  series hostmem   1 $A_KS
  series base_b1   1 $A_KS
  series dc_b1     1 $A_KS
  series dc        1 64 127
  series base32    1 $KS32
  series hostmem32 1 $KS32
  echo "===== extras  $(date -u)" >&2
  series base_b16   1 $FEW_KS
  series dc_b16     1 $FEW_KS
  series hostmem_b1 1 $FEW_KS
  series depth512   1 $FEW_KS
  series depth2048  1 $FEW_KS
  echo "===== pass 2 (repeats)  $(date -u)" >&2
  series hostmem   2 $A_KS
  series hostmem32 2 $KS32
  series dc_b1     2 $A_KS
  series base_b1   2 $A_KS
  echo "===== latency arms  $(date -u)" >&2
  lseries hostmem 1 $LAT_KS
  lseries dc_b1   1 $LAT_KS
  lseries base_b1 1 $LAT_KS ;;
rcsweep)
  # 8 nodes / 32 PEs, single rack (2026-09-03: the 32-node all-to-all was
  # throttled by slow inter-rack paths on three node sets while 8 nodes in one
  # rack reproduce stage 2 exactly). Contexts at constant fan-out K=31: RC =
  # CTAS swept, ctx/NIC = RC x 31 (16 -> 496 ... 128 -> 3,968), every RC level
  # anchored by its own K=2 control. DC arms get NUM_DCI = CTAS.
  RCS=${RCS:-"16 32 48 64 96 128"}
  KMAX=$(( NPES - 1 ))
  SW_ARMS=${SW_ARMS:-"base hostmem base_b1 dc_b1"}
  for REP in $(seq 1 "${REPS:-2}"); do
    echo "===== rcsweep pass $REP  $(date -u)" >&2
    for RC in $RCS; do
      CUR_RC=$RC
      for ARM in $SW_ARMS; do
        [[ $ARM == base && $REP -gt 1 ]] && continue
        rate_point "k_${ARM}_rc${RC}_c_k2_p${REP}" "$ARM" 2 "$REP"
        rate_point "k_${ARM}_rc${RC}_a_k${KMAX}_p${REP}" "$ARM" "$KMAX" "$REP"
      done
    done
  done
  CUR_RC=64
  echo "===== rcsweep extras  $(date -u)" >&2
  rate_point "k_dc_rc64_a_k${KMAX}_p1" dc "$KMAX" 1
  for D in 512 2048; do rate_point "k_depth${D}_rc64_a_k${KMAX}_p1" "depth$D" "$KMAX" 1; done
  CUR_RC=96
  for D in 512 2048; do rate_point "k_depth${D}_rc96_a_k${KMAX}_p1" "depth$D" "$KMAX" 1; done
  for RC in 16 64 128; do CUR_RC=$RC; lat_point "l_hostmem_rc${RC}_a_k${KMAX}_p1" hostmem "$KMAX" 1; lat_point "l_base_rc${RC}_a_k${KMAX}_p1" base "$KMAX" 1; done
  CUR_RC="" ;;
dctsweep)
  # K5.2/K5.4 on P-H100: DCT count varied at the DC knee
  # with everything else fixed (8 nodes / 32 PEs, fan-out 31, DC bursts of
  # 256 WQEs per destination, one exclusive DCI per CTA, RC=CTAS in RCS).
  # NUM_DCT is the responder-side DCT count per PE; the DCT a CTA targets is
  # picked by CTA id (ibgda_get_dct_id), so at NUM_DCT=1 every DCI of every
  # PE lands on one DCT per target NIC. Preflight first: the RC base arm at
  # RC=16, K=2 vs K=31 (rcsweep_45383707: 539.2 vs 539.6 M msg/s per node);
  # K=31/K=2 < 0.9 means a slow path in this node set -> exit 3.
  DCTS=${DCTS:-"1 2 4 8"}
  RCS=${RCS:-"64 96"}
  KMAX=$(( NPES - 1 ))
  echo "===== dctsweep preflight  $(date -u)" >&2
  CUR_RC=16
  rate_point "k_base_rc16_c_k2_p0" base 2 0
  rate_point "k_base_rc16_a_k${KMAX}_p0" base "$KMAX" 0
  pf=$(awk -F, -v a="k_base_rc16_c_k2_p0" -v b="k_base_rc16_a_k${KMAX}_p0" '$25==a{sa+=$10;na++} $25==b{sb+=$10;nb++} END{if(na&&nb) printf "%.2f", (sb/nb)/(sa/na)}' "$CSV_R")
  pfabs=$(awk -F, -v a="k_base_rc16_c_k2_p0" '$25==a{s+=$10;n++} END{if(n) printf "%.1f", s/n*4}' "$CSV_R")
  echo "   preflight: K=${KMAX} / K=2 = ${pf:-na} (rcsweep_45383707: 1.00), K=2 per node ${pfabs:-na} M msg/s (539.2)" >&2
  if [[ -z $pf ]] || awk -v p="$pf" -v a="${pfabs:-0}" 'BEGIN{exit !(p < 0.9 || a < 485)}'; then
    echo "!! PREFLIGHT FAILED (ratio ${pf:-na}, per-node ${pfabs:-na}) -- see perPE min hosts above" >&2
    [[ ${PREFLIGHT_ABORT:-1} -eq 1 ]] && { echo "!! aborting (PREFLIGHT_ABORT=0 to continue anyway)" >&2; exit 3; }
  else
    echo "   PREFLIGHT OK" >&2
  fi
  for REP in $(seq 1 "${REPS:-2}"); do
    echo "===== dctsweep pass $REP  $(date -u)" >&2
    for RC in $RCS; do
      CUR_RC=$RC
      # RC twin at this level (one pass): the same active count on RC QPs
      [[ $REP -eq 1 ]] && rate_point "k_base_rc${RC}_a_k${KMAX}_p1" base "$KMAX" 1
      for D in $DCTS; do
        NUM_DCT=$D
        rate_point "k_dcb1_dct${D}_rc${RC}_c_k2_p${REP}" dc_b1 2 "$REP"
        rate_point "k_dcb1_dct${D}_rc${RC}_a_k${KMAX}_p${REP}" dc_b1 "$KMAX" "$REP"
      done
    done
  done
  CUR_RC="" ;;
*) echo "!! unknown SCHED=$SCHED" >&2; exit 1 ;;
esac

echo "===== knee run done -> $OUT  $(date -u)" >&2
