#!/usr/bin/env bash
# Axis ICM, stage 3, on MareNostrum 5 -- A2 knee localization.
#
# Stage 2 bracketed the knee between 1,008 and 2,032 active contexts/NIC: the
# 1,008-context cell held 102% of the node wall, the 2,032-context cell 58%.
# That leaves two readings the data cannot separate:
#   (i)  a hard capacity boundary at 1,024 contexts -- a power of two, i.e. an
#        ICM cache that stops fitting -- where 1,008 is simply the last point
#        that fits; or
#   (ii) the smooth min(wall, k/ctx) crossover at ~1,200 that the stage-2 fit
#        implies (per-NIC rate = 1.27e5 * ctx^-0.970, R^2 = 0.991).
# Stage 3 samples densely enough to tell them apart, and adds the control that
# stage 2 could not run: contexts varied at *constant* fan-out.
#
# Why npes=128 throughout. Active contexts/NIC = RC_PER_PE x cycle_peers, but
# QPs *created* = RC_PER_PE x (npes-1) regardless of cycle_peers. Holding npes
# fixed therefore pins allocation while the active working set sweeps, so the
# whole stage is self-controlling for created-but-idle contexts -- the control
# stage 1b established at 2 PEs, here at EP scale for free. 128 PEs is also the
# smallest npes whose reach (16 x 127 = 2,032 ctx) brackets the knee, so it
# needs only 32 nodes.
#
# Series A -- dense breakpoint scan. RC = CTAS = 16 (one private QP per
#   (CTA, peer) pair, no QP sharing), cycle_peers swept so ctx/NIC lands at
#   16-context resolution across 1,024. This is the measurement.
#
# Series B -- constant-fan-out control. Series A varies contexts and fan-out
#   together. Raising QPs-per-peer instead (RC and CTAS together, so every CTA
#   keeps a private QP) varies contexts at fixed peer count:
#       ctx 1,024 = K64 x RC16 (series A)  vs  K32 x RC32
#       ctx 1,536 = K64 x RC24             vs  K32 x RC48
#       ctx 2,048 = K64 x RC32             vs  K127 x RC16 (2,032, series A)
#   Matched context counts at 2x different fan-out. If they agree, contexts
#   govern and fan-out is excluded. Stage 1a licenses co-scaling CTAs with RC:
#   8 B rate is flat from 16 to 64 active QPs (257.4 -> 255.1 M msg/s), so the
#   offered load barely moves across the series.
#
# Series C -- wall reference. RC=16, cycle_peers=2, re-confirming the 524.9
#   M msg/s per-node wall in-run (it is what series A is normalized against).
#
# Repeats are the outer loop, so the three passes are separated in time and
# any drift (thermal, fabric load, node health) cannot alias onto the context
# axis. Stage 2 ran one pass per cell; per-cell reproducibility was ~+-10
# points, which is why a breakpoint needs repeats to be estimable at all.
#
# Geometry, controls and caveats are inherited from stage 2: 1 PE per GPU,
# NVSHMEM_DISABLE_P2P=1 so same-node peers still cross the NIC, one symmetric
# heap MR throughout, cyclic rank distribution so --peer-xor probe pairs are
# cross-node. Every cell runs at 4 PEs/node -- do not compare these numbers to
# stage-2 cells measured at 1 or 2 PEs/node (the node wall differs).
#
# Usage (inside an salloc/sbatch with >= 32 nodes x 4 GPUs):
#   [STAMP=...] [REPS=3] [NPES=128] scripts/knee/run_icm_mn5_stage3.sh
set -uo pipefail
HERE="$(cd "$(dirname "$0")/../.." && pwd)"
NVENV=${NVENV:-env/nvshmem345_mn5.sh}
source "$HERE/$NVENV"
export NVSHMEM_DISABLE_P2P=1
STAMP=${STAMP:-$(date -u +%Y%m%dT%H%M%SZ)}
BIN=${BIN:-$HERE/Experiments/ibgda_bench_mn5}
IBDEVS=(mlx5_0 mlx5_1 mlx5_4 mlx5_5)
NPES=${NPES:-128}
REPS=${REPS:-3}
NNODES=$(scontrol show hostnames "$SLURM_JOB_NODELIST" | wc -l)

# Series A: cycle_peers -> ctx/NIC at RC=16. Dense (16-ctx steps) across 1,024,
# coarse in the wings.
#   40 48 56 -> 640 768 896      58..66 -> 928 960 976 992 1008 1024 1040 1056
#   68 70 72 -> 1088 1120 1152   76 80 88 96 112 127 -> 1216 1280 1408 1536 1792 2032
A_KS=${A_KS:-"40 48 56 58 60 61 62 63 64 65 66 68 70 72 76 80 88 96 112 127"}
# Series B: "<cycle_peers>:<rc=ctas>" -- contexts at constant fan-out.
B_CELLS=${B_CELLS:-"32:32 64:24 32:48 64:32"}

if (( NPES > NNODES * 4 )); then
  echo "!! npes=$NPES needs $(( (NPES + 3) / 4 )) nodes, have $NNODES" >&2; exit 1
fi
if (( NPES % 4 != 0 )); then
  echo "!! npes=$NPES must be a multiple of 4 (NVSHMEM needs equal PEs/node)" >&2; exit 1
fi

HDR="mode,host,transport,bytes,ctas,threads,iters,msgs,ms,mmps,gbps,p50_ns,p99_ns,pe,\
sm_mhz,min_ns,p10_ns,p90_ns,p999_ns,max_ns,mean_ns,p50_first_ns,bg_ctas,bg_mmps"
EXTRA="tag,npes,rc_per_pe,cycle_peers,ctas_cfg,series,rep,handler,validate_bad,rcode"

OUT="$HERE/results/axisICM_mn5/$STAMP"; mkdir -p "$OUT"
{ echo "== $(date -u) STAMP=$STAMP JOB=${SLURM_JOB_ID:-} NODES=$SLURM_JOB_NODELIST"
  echo "== npes=$NPES reps=$REPS A_KS=[$A_KS] B_CELLS=[$B_CELLS]"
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

# run_point <csv> <tag> <rc> <cycle> <ctas> <series> <rep> <extra bench args...>
run_point() {
  local csv=$1 tag=$2 rc=$3 cyc=$4 ctas=$5 series=$6 rep=$7; shift 7
  local nodes=$(( NPES < NNODES ? NPES : NNODES ))
  local tpn=$(( (NPES + nodes - 1) / nodes ))
  local raw="$OUT/raw_${tag}.log"
  echo "-- $tag (npes=$NPES nodes=$nodes tpn=$tpn rc=$rc cycle=$cyc ctas=$ctas ctx=$(( rc * cyc )))" >&2
  snap "${tag}_pre"
  ( export NVSHMEM_IBGDA_NUM_RC_PER_PE=$rc NVSHMEM_IBGDA_RC_MAP_BY=cta
    timeout 900 srun --mpi=pmi2 -N "$nodes" -n "$NPES" --ntasks-per-node="$tpn" \
      --distribution=cyclic --gpus-per-task=1 --overlap --export=ALL \
      "$BIN" "$@" ) > "$raw" 2>&1
  local rcode=$?
  snap "${tag}_post"
  local hline; hline=$(grep -m1 -oE "NIC handler will be [A-Za-z_ ]+ backend" "$raw" \
                       | sed 's/NIC handler will be //; s/ backend//; s/ /_/g')
  local val; val=$(grep -hoE "mismatched=[0-9]+" "$raw" | grep -oE "[0-9]+" | sort -rn | head -1)
  grep -hE "^(msgrate|latload)," "$raw" \
    | sed "s/\$/,$tag,$NPES,$rc,$cyc,$ctas,$series,$rep,${hline:-none},${val:-na},$rcode/" >> "$csv"
  [[ $rcode -ne 0 ]] && echo "   !! rc=$rcode for $tag" >&2
  return 0
}

rate_point() {  # rate_point <tag> <rc> <cycle> <ctas> <series> <rep>
  run_point "$CSV_R" "$@" \
    --mode msgrate --bytes 8 --iters 2000 --ctas "$4" --threads 256 \
    --cycle-peers "$3" --boost-ms 200
}

lat_point() {   # lat_point <tag> <rc> <cycle> <ctas> <series> <rep>
  run_point "$CSV_L" "$@" \
    --mode latload --bytes 8 --iters 2000 --bg-ctas "$4" \
    --cycle-peers "$3" --peer-xor --boost-ms 200
}

CSV_R="$OUT/axisICM_s3_rate.csv";  echo "$HDR,$EXTRA" > "$CSV_R"
CSV_L="$OUT/axisICM_s3_lat.csv";   echo "$HDR,$EXTRA" > "$CSV_L"

for REP in $(seq 1 "$REPS"); do
  echo "===== pass $REP/$REPS" >&2

  # Series C first each pass: the wall reference, so drift in the normalizer
  # is visible per pass rather than inferred.
  rate_point "r3_c_k2_rc16_p${REP}" 16 2 16 C "$REP"

  # Series A: dense scan, RC = CTAS = 16.
  for K in $A_KS; do
    rate_point "r3_a_k${K}_rc16_p${REP}" 16 "$K" 16 A "$REP"
  done

  # Series B: contexts at constant fan-out, RC = CTAS together.
  for CELL in $B_CELLS; do
    K=${CELL%%:*}; RC=${CELL##*:}
    rate_point "r3_b_k${K}_rc${RC}_p${REP}" "$RC" "$K" "$RC" B "$REP"
  done

  # Latency arm, first pass only: the tail is a coarse instrument here (stage 2
  # showed p99 rising smoothly through this whole range), so one pass over the
  # scan plus the wall reference is enough to place it against the rate knee.
  if (( REP == 1 )); then
    lat_point "l3_c_k2_rc16_p${REP}" 16 2 16 C "$REP"
    for K in $A_KS; do
      lat_point "l3_a_k${K}_rc16_p${REP}" 16 "$K" 16 A "$REP"
    done
  fi
done

echo "===== axisICM_mn5 stage 3 done -> $OUT" >&2
