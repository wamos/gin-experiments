#!/usr/bin/env bash
# run_sec62b.sh -- follow-ups to the one-operation measurements (sec62).
#
#   proxyfloor   the one that matters: what a proxy costs when it is not
#                paying a PCIe read, a system-scope release and an atomic
#                per descriptor. 18 mini-proxy variants x issue/putc/rtt.
#   proxystages  the CPU hop decomposed with host rdtsc stamps
#                (descriptor-seen | post-returned | CQE-seen | published)
#   proxygates   G3 on the proxy: +50 us responder hold must move rtt by
#                exactly +50, else the probe is not a round trip
#   proxyt4      the best variant at T4/R32/B16
#   warpcheck    32/issue against the batch-1 packed rate, per BUILD
#                (an earlier "+1 %" crossed o5p2's issue with o2p1's rate)
#   fencedrain   MGDA_STAGE_DEP: a dbrec load between the doorbell store
#                and the t_db stamp. Does the doorbell stage grow and the
#                wait shrink by the same amount?
#   hygiene      cross-switch wire bracket redo, p_lat validator rerun,
#                host-only ib_write_lat across the pair matrix + ACS/IOMMU
#
# Everything runs on PAIR A (kolyoz41,kolyoz58): every other P-IB latency in
# the paper was measured there. Usage:
#   JOBID=<id> scripts/oneop/run_sec62b.sh                       # all legs
#   JOBID=<id> LEGS="proxyfloor" REPS=3 scripts/oneop/run_sec62b.sh
set -uo pipefail
HERE="$(cd "$(dirname "$0")/../.." && pwd)"
JOBID=${JOBID:-${SLURM_JOB_ID:-}}
PAIR=${PAIR:-kolyoz41,kolyoz58}
REPS=${REPS:-3}
ITERS=${ITERS:-5000}
RTT_ITERS=${RTT_ITERS:-5000}
MITERS=${MITERS:-20000}                # mini-gda lat/issue iterations
MWARMUP=${MWARMUP:-1000}
NIC=${NIC:-mlx5_0}
XDEV=${XDEV:-mlx5_4}
DEV=${DEV:-auto}
CPU_BASE=${CPU_BASE:-8}
STAMP=${STAMP:-$(date -u +%Y%m%dT%H%M%SZ)}
OUT=${OUT:-$HERE/results/sec62b/$STAMP}; mkdir -p "$OUT"
RAW="$OUT/raw.log"
N1=${PAIR%%,*}; N2=${PAIR##*,}
PAIRTAG=${PAIR//,/-}
LEGS=${LEGS:-"proxyfloor proxystages proxygates proxyt4 warpcheck fencedrain hygiene"}

SRUN="srun ${JOBID:+--jobid=$JOBID} --mpi=pmix -w $PAIR -N2 --ntasks-per-node=1 \
      --gpus-per-task=1 --overlap --export=ALL"
# 2026-09-11: INIT=<node> makes that node rank 0 (the initiator) regardless of
# srun's -w normalisation (same block as run_sec62.sh / run_ladder.sh).
if [[ -n "${INIT:-}" ]]; then
  _TGT=$(echo "$PAIR" | tr ',' '\n' | grep -v "^$INIT$" | head -1)
  printf '%s\n%s\n' "$INIT" "$_TGT" > "$OUT/hostfile"; export SLURM_HOSTFILE="$OUT/hostfile"
  SRUN="srun ${JOBID:+--jobid=$JOBID} --mpi=pmix -m arbitrary -N2 -n2 --ntasks-per-node=1 --gpus-per-task=1 --overlap --export=ALL"
fi
MPROXY=${MPROXY:-$HERE/Experiments/mproxy_bench}   # override with a staged copy
MPROXY_REF=${MPROXY_REF:-$HERE/Experiments/mproxy_bench_ref}  # pre-sec62b source, same session
MGDA=${MGDA:-$HERE/Experiments/mgda_bench}
NV=${NV:-$HERE/Experiments/ibgda_bench_372b}           # p_lat validator fix
GIN=${GIN:-$HERE/Experiments/gin_bench_231f}

# ---------------------------------------------------------------- outputs ---
LIB="$OUT/proxy.csv"
LHDR="mode,host,transport,bytes,ctas,threads,iters,msgs,ms,mmps,gbps,p50_ns,p99_ns,pe,\
sm_mhz,min_ns,p10_ns,p90_ns,p999_ns,max_ns,mean_ns,p50_first_ns,bg_ctas,bg_mmps"
[[ -s "$LIB" ]] || echo "$LHDR,rep,pair,stack,cfg" > "$LIB"
MLAT="$OUT/minigda_lat.csv"
MHDR="impl,host,mode,uar,fence,sqloc,inline,bytes,iter,dev_ns,wqe_ctr,spins,\
transport,dcts,submitters,db_order,poll_order,sm_mhz,gpu_bdf,nic"
[[ -s "$MLAT" ]] || echo "$MHDR,rep,pair,cell,cfg" > "$MLAT"
MRATE="$OUT/minigda_rate.csv"
# NOTE: mgda_bench's msgrate row ends with gpu_bdf,nic like its lat row does.
# The 20260902T173228Z pass was run with a header that omitted those two, so
# analyze_sec62b.py reads this file POSITIONALLY (mops is field 12, the last
# three fields are rep,pair,cfg) and is unaffected by the header above it.
[[ -s "$MRATE" ]] || echo "impl,host,mode,uar,fence,sqloc,inline,bytes,qps,posts,batch,\
elapsed_ns,mops,sm_mhz,transport,dcts,submitters,db_order,poll_order,gpu_bdf,nic,rep,pair,cfg" > "$MRATE"
WIRE="$OUT/wire.csv"
[[ -s "$WIRE" ]] || echo "cell,rep,pair,stack,cfg,mode,when,host,ibdev,xmit_pkts,rcv_pkts" > "$WIRE"
STGDIR="$OUT/stages"; mkdir -p "$STGDIR"
PSTGDIR="$OUT/proxy_stages"; mkdir -p "$PSTGDIR"

CELL=0
snap() {  # snap <when> <rep> <stack> <cfg> <mode> <ibdev>
  local when=$1 rep=$2 stack=$3 cfg=$4 mode=$5 dev=$6
  srun ${JOBID:+--jobid=$JOBID} -w "$PAIR" -N2 --ntasks-per-node=1 --overlap --export=ALL \
    bash -c "echo \"\$(hostname) \$(cat /sys/class/infiniband/$dev/ports/1/counters/port_xmit_packets) \$(cat /sys/class/infiniband/$dev/ports/1/counters/port_rcv_packets)\"" \
    </dev/null 2>/dev/null | while read -r h x r; do
      echo "$CELL,$rep,$PAIRTAG,$stack,$cfg,$mode,$when,$h,$dev,$x,$r" >> "$WIRE"
    done
}

# srun in this allocation intermittently accepts a step that never reaches
# MPI_Init (28 of 203 cells on one sec62 pass). Bound each attempt, retry once.
TO=${TO:-120}   # a healthy cell takes ~15 s; a stalled srun step never says anything
run_retry() {  # run_retry <outcsv> <grep-re> <suffix> <timeout> -- <cmd...>
  local ocsv=$1 re=$2 sfx=$3 to=$4; shift 4; [[ "$1" == "--" ]] && shift
  local before after a
  for a in 1 2; do
    before=$(wc -l < "$ocsv")
    ( timeout "$to" $SRUN "$@" </dev/null 2>>"$RAW" ) \
      | grep -E "$re" | sed "s/\$/$sfx/" >> "$ocsv"
    after=$(wc -l < "$ocsv")
    [[ "$after" -gt "$before" ]] && return 0
    echo "### EMPTY attempt $a (timeout ${to}s), retrying: $*" >> "$RAW"
    sleep 5
  done
  echo "### GAVE UP after 2 attempts: $*" >> "$RAW"
  return 1
}

# prox <rep> <cfg> <bin> -- <args...>
prox() {
  local rep=$1 cfg=$2 bin=$3; shift 3; [[ "$1" == "--" ]] && shift
  CELL=$((CELL + 1))
  echo "### cell=$CELL rep=$rep mproxy/$cfg | $bin $*" >> "$RAW"
  snap pre "$rep" mproxy "$cfg" - "$NIC"
  run_retry "$LIB" "^mproxy_" ",$rep,$PAIRTAG,mproxy,$cfg" "$TO" -- "$bin" "$@"
  snap post "$rep" mproxy "$cfg" - "$NIC"
}
# mgda <rep> <cell> <cfg> <binary> -- <args...>
mgda() {
  local rep=$1 name=$2 cfg=$3 bin=$4; shift 4; [[ "$1" == "--" ]] && shift
  CELL=$((CELL + 1))
  local dev="$DEV"; [[ "$cfg" == *xswitch* ]] && dev="$XDEV"
  local wdev="$dev"; [[ "$wdev" == auto ]] && wdev="$NIC"
  echo "### cell=$CELL rep=$rep minigda/$name/$cfg | $bin $* --dev $dev" >> "$RAW"
  snap pre "$rep" minigda "$cfg" "$name" "$wdev"
  run_retry "$MLAT" "^minigda" ",$rep,$PAIRTAG,$name,$cfg" "$TO" -- "$bin" --dev "$dev" "$@"
  snap post "$rep" minigda "$cfg" "$name" "$wdev"
}
# mgrate <rep> <cfg> <binary> -- <args...>   (msgrate rows, no wire bracket)
mgrate() {
  local rep=$1 cfg=$2 bin=$3; shift 3; [[ "$1" == "--" ]] && shift
  CELL=$((CELL + 1))
  echo "### cell=$CELL rep=$rep minigda-rate/$cfg | $bin $*" >> "$RAW"
  run_retry "$MRATE" "^minigda" ",$rep,$PAIRTAG,$cfg" 600 -- "$bin" --dev "$DEV" "$@"
}
# libcell <rep> <stack> <cfg> <envfile|-> <grep-re> -- <bin+args...>
libcell() {
  local rep=$1 stack=$2 cfg=$3 envf=$4 re=$5; shift 5; [[ "$1" == "--" ]] && shift
  CELL=$((CELL + 1))
  echo "### cell=$CELL rep=$rep $stack/$cfg | $*" >> "$RAW"
  ( [[ "$envf" != - ]] && source "$HERE/$envf"
    [[ -n "${POSTENV:-}" ]] && eval "export $POSTENV"
    run_retry "$LIB" "$re" ",$rep,$PAIRTAG,$stack,$cfg" 300 -- "$@" )
}

# ------------------------------------------------------- mini-proxy variants ---
# The 16-cell cross (push x inline x consumed-cache x
# compl), plus --producer single alone and stacked on the full floor. The
# name is the knob tag the binary itself prints in the transport column, so a
# row can never be attributed to the wrong variant.
MPBASE="--dev $NIC --buf gpu --cpu-base $CPU_BASE --threads 1 --rings 1 --chain 1"
variants() {
  local p i c g
  for p in "" "--push plain"; do
   for i in "" "--inline on"; do
    for c in "" "--consumed-cache on"; do
     for g in "" "--compl gpu"; do
       local nm=""
       [[ -n "$p" ]] && nm="${nm}_pl"; [[ -n "$i" ]] && nm="${nm}_id"
       [[ -n "$c" ]] && nm="${nm}_cc"; [[ -n "$g" ]] && nm="${nm}_cg"
       echo "${nm:-_shipped}|$p $i $c $g"
     done
    done
   done
  done
  echo "_sp|--producer single"
  echo "_pl_id_cc_cg_sp|--push plain --inline on --consumed-cache on --compl gpu --producer single"
}
FLOOR="--push plain --inline on --consumed-cache on --compl gpu --producer single"

one_rep() {
  local r=$1
  for leg in $LEGS; do
  case "$leg" in
  proxyfloor)
    echo "== rep$r proxy floor: 18 variants x issue/putc/rtt $(date -u +%H:%M:%S)" >&2
    # the shipped-behaviour control from the pre-sec62b source, same session:
    # the reproduction gate is against this, not only against the old stamp.
    for m in issue putc rtt; do
      prox "$r" "ref_$m" "$MPROXY_REF" -- $MPBASE --mode "$m" --bytes 8 --iters "$ITERS"
    done
    local v nm fl
    while IFS='|' read -r nm fl; do
      for m in issue putc rtt; do
        prox "$r" "${nm#_}_$m" "$MPROXY" -- $MPBASE --mode "$m" --bytes 8 --iters "$ITERS" $fl
      done
    done < <(variants) ;;
  proxystages)
    echo "== rep$r proxy CPU-hop stages $(date -u +%H:%M:%S)" >&2
    for V in "shipped:" "pl_id:--push plain --inline on" "floor:$FLOOR"; do
      local nm=${V%%:*} fl=${V#*:}
      # 2026-09-11: --dump keeps every GPU sample next to the CPU stage stamps
      # (same slot order), so an rtt/putc outlier can be matched to the host
      # gap that caused it (proxy tail).
      prox "$r" "stg_${nm}_putc" "$MPROXY" -- $MPBASE --mode putc --bytes 8 --iters "$ITERS" \
           $fl --stages-file "$PSTGDIR/putc_${nm}_r${r}.csv" --dump "$PSTGDIR/putc_${nm}_r${r}.samples.csv"
      prox "$r" "stg_${nm}_rtt" "$MPROXY" -- $MPBASE --mode rtt --bytes 8 --iters "$RTT_ITERS" \
           $fl --stages-file "$PSTGDIR/rtt_${nm}_r${r}.csv" --dump "$PSTGDIR/rtt_${nm}_r${r}.samples.csv"
    done ;;
  proxygates)
    echo "== rep$r proxy G3 (+50 us responder hold) $(date -u +%H:%M:%S)" >&2
    prox "$r" "shipped_rtt_d50u" "$MPROXY" -- $MPBASE --mode rtt --bytes 8 --iters "$RTT_ITERS" \
         --resp-delay-ns 50000
    prox "$r" "floor_rtt_d50u" "$MPROXY" -- $MPBASE --mode rtt --bytes 8 --iters "$RTT_ITERS" \
         $FLOOR --resp-delay-ns 50000 ;;
  proxyt4)
    echo "== rep$r proxy T4/R32/B16 $(date -u +%H:%M:%S)" >&2
    local T4="--dev $NIC --buf gpu --cpu-base $CPU_BASE --threads 4 --rings 32 --chain 16"
    for m in issue putc rtt; do
      prox "$r" "T4_shipped_$m" "$MPROXY" -- $T4 --mode "$m" --bytes 8 --iters "$ITERS"
      prox "$r" "T4_floor_$m"   "$MPROXY" -- $T4 --mode "$m" --bytes 8 --iters "$ITERS" $FLOOR
    done ;;
  warpcheck)
    echo "== rep$r warp check: issue and packed rate on the SAME build $(date -u +%H:%M:%S)" >&2
    for c in 5p2 2p1; do
      mgda "$r" "o$c" "wc_inline8" "${MGDA}_o$c" -- --mode issue --bytes 8 --inline on \
           --iters "$MITERS" --warmup "$MWARMUP" --stamp on
      for B in 1 16; do
        mgrate "$r" "o${c}_packed_q32_b${B}" "${MGDA}_o$c" -- --mode msgrate --bytes 8 --inline on \
               --posts 65536 --qps 32 --packed on --batch "$B" --uar-per-qp on
      done
    done ;;
  fencedrain)
    echo "== rep$r fence drain (MGDA_STAGE_DEP) $(date -u +%H:%M:%S)" >&2
    for c in 0p0 5p2 2p1 1p1; do
      for d in 0 1 2; do
        local bin="${MGDA}_o$c"; [[ $d != 0 ]] && bin="${MGDA}_sdep${d}_o$c"
        mgda "$r" "o$c" "dep${d}_stages8" "$bin" -- --mode lat --bytes 8 --inline on \
             --iters "$MITERS" --warmup "$MWARMUP" --stamp on --stages on \
             --stages-file "$STGDIR/dep${d}_o${c}_r${r}.csv"
        # no-stages control from the same binary: the dep load is in the stage
        # path only, so this row must not move with d.
        mgda "$r" "o$c" "dep${d}_inline8" "$bin" -- --mode lat --bytes 8 --inline on \
             --iters "$MITERS" --warmup "$MWARMUP" --stamp on
      done
    done ;;
  hygiene)
    echo "== rep$r hygiene: cross-switch redo + p_lat $(date -u +%H:%M:%S)" >&2
    for c in 5p2 2p1; do
      mgda "$r" "o$c" xswitch_inline8 "${MGDA}_o$c" -- --mode issue --bytes 8 --inline on \
           --iters "$MITERS" --warmup "$MWARMUP" --stamp on
      mgda "$r" "o$c" xswitch_inline8 "${MGDA}_o$c" -- --mode lat --bytes 8 --inline on \
           --iters "$MITERS" --warmup "$MWARMUP" --stamp on
      mgda "$r" "o$c" xswitch_rtt "${MGDA}_o$c" -- --mode rtt --iters "$RTT_ITERS" --warmup "$MWARMUP"
    done
    ( export NVSHMEM_HCA_LIST=$NIC:1
      POSTENV="NVSHMEM_IBGDA_NUM_RC_PER_PE=2 NVSHMEM_IB_ENABLE_IBGDA=1"
      libcell "$r" ibgda rc2_p_lat_fixed env/nvshmem372_env.sh "^p_lat" -- \
              "$NV" --mode p_lat --bytes 8 --iters 5000 --boost-ms 200 ) ;;
  esac
  done
}

# --------------------------------------------------------------- provenance ---
{
  echo "stamp=$STAMP pair=$PAIR jobid=$JOBID reps=$REPS legs=$LEGS"
  echo "iters=$ITERS rtt_iters=$RTT_ITERS miters=$MITERS nic=$NIC xdev=$XDEV dev=$DEV cpu_base=$CPU_BASE"
  echo "nvcc: $(nvcc --version | tail -1)"
  for b in "$MPROXY" "$MPROXY_REF" "$NV" "$GIN"; do
    echo "$(basename "$b"): $(md5sum "$b" 2>/dev/null | cut -c1-12) $(stat -c %y "$b" 2>/dev/null | cut -c1-19)"
  done
  for b in o0p0 o5p2 o2p1 o1p1 sdep1_o0p0 sdep1_o5p2 sdep1_o2p1 sdep1_o1p1 \
           sdep2_o0p0 sdep2_o5p2 sdep2_o2p1 sdep2_o1p1; do
    echo "mgda_bench_$b: $(md5sum "${MGDA}_$b" 2>/dev/null | cut -c1-12)"
  done
} > "$OUT/versions.txt" 2>&1

# G4b: the MGDA_STAGE_DEP binaries must carry EXACTLY ONE extra strong load
# over their MGDA_STAGE_DEP=0 twin, at the scope their name claims, and be
# otherwise identical. ptxas silently drops a dead acquire, so this gate is
# what proves the probe is in the binary at all.
{
  echo "G4b MGDA_STAGE_DEP SASS gate -- sm_90a, $(nvcc --version | tail -1)"
  for c in 0p0 5p2 2p1 1p1; do
    b0=$(cuobjdump -sass "${MGDA}_o$c" 2>/dev/null | grep -cE 'LDG\.E\.STRONG\.GPU')
    s0=$(cuobjdump -sass "${MGDA}_o$c" 2>/dev/null | grep -cE 'LDG\.E\.STRONG\.SYS')
    b1=$(cuobjdump -sass "${MGDA}_sdep1_o$c" 2>/dev/null | grep -cE 'LDG\.E\.STRONG\.GPU')
    s2=$(cuobjdump -sass "${MGDA}_sdep2_o$c" 2>/dev/null | grep -cE 'LDG\.E\.STRONG\.SYS')
    v=PASS
    [[ $((b1 - b0)) -eq 1 ]] || v="FAIL(dep1 gpu-load delta $((b1 - b0)))"
    [[ $((s2 - s0)) -eq 1 ]] || v="$v FAIL(dep2 sys-load delta $((s2 - s0)))"
    printf "o%-5s dep0: GPU=%s SYS=%s | dep1 GPU=%s | dep2 SYS=%s  %s\n" \
           "$c" "$b0" "$s0" "$b1" "$s2" "$v"
  done
} > "$OUT/sass_gate_dep.txt" 2>&1

# Topology + placement, once per node.
for h in $N1 $N2; do
  srun ${JOBID:+--jobid=$JOBID} -w "$h" -N1 -n1 --overlap --export=ALL bash -c '
    echo "== $(hostname)"; nvidia-smi topo -m 2>/dev/null
    echo "-- gpu bdf"; nvidia-smi --query-gpu=index,pci.bus_id --format=csv,noheader
    echo "-- cmdline"; cat /proc/cmdline
    echo "-- iommu"; ls /sys/class/iommu 2>/dev/null
    echo "-- gdrcopy"; ls -l /dev/gdrdrv 2>/dev/null; lsmod | grep -E "^gdrdrv"
    echo "-- cpu topology"; lscpu | grep -E "NUMA|Model name|Thread|Core"
    echo "-- ib devices"
    for d in /sys/class/infiniband/*; do
      n=$(basename $d); p=$(readlink -f $d/device)
      echo "$n ${p##*/} numa=$(cat $p/numa_node 2>/dev/null) \
speed=$(cat $p/current_link_speed 2>/dev/null) width=$(cat $p/current_link_width 2>/dev/null) \
lid=$(cat $d/ports/1/lid 2>/dev/null) rate=$(cat $d/ports/1/rate 2>/dev/null) \
fw=$(cat $d/fw_ver 2>/dev/null) path=$p"
    done
    echo "-- iommu groups: $(ls /sys/kernel/iommu_groups 2>/dev/null | wc -l) (0 = no translation, iommu=pt)"
    echo "-- acs capability on every PCI bridge (empty = none present anywhere)"
    n=0
    for bdf in $(lspci -D 2>/dev/null | awk "/PCI bridge/ {print \$1}"); do
      a=$(setpci -s $bdf ECAP_ACS+6.w 2>/dev/null) && { echo "bridge $bdf ACS_CTRL=$a"; n=$((n+1)); }
    done
    echo "bridges with an ACS capability: $n of $(lspci -D 2>/dev/null | grep -ci "PCI bridge")"' </dev/null > "$OUT/topo_$h.txt" 2>&1
done

echo "== sec62b pair=$PAIR reps=$REPS legs=$LEGS -> $OUT" >&2
for r in $(seq 1 "$REPS"); do
  echo "===== REP $r/$REPS $(date -u +%H:%M:%S) =====" >&2
  one_rep "$r"
done

# ------------------------------------------------ host-only latency matrix ---
# If host memory across kolyoz41 shows the same +1.9 us, the per-node cost is
# NIC/fabric side, not the GPU-NIC PCIe path.
if [[ " $LEGS " == *" hygiene "* ]]; then
  {
    echo "== ib_write_lat -d $NIC -s 8, HOST memory, both directions"
    for P in "kolyoz59 kolyoz60" "kolyoz41 kolyoz58" "kolyoz41 kolyoz59" "kolyoz58 kolyoz59"; do
      set -- $P
      for dir in "$1 $2" "$2 $1"; do
        set -- $dir
        srun ${JOBID:+--jobid=$JOBID} -w "$2" -N1 -n1 --overlap --export=ALL \
             ib_write_lat -d "$NIC" -s 8 -n 5000 -F </dev/null >/dev/null 2>&1 &
        sp=$!
        sleep 3
        echo "-- $1 -> $2"
        srun ${JOBID:+--jobid=$JOBID} -w "$1" -N1 -n1 --overlap --export=ALL \
             ib_write_lat -d "$NIC" -s 8 -n 5000 -F "$2" </dev/null 2>&1 | tail -4
        wait $sp 2>/dev/null
      done
    done
  } > "$OUT/hostlat.txt" 2>&1
fi

echo "===== sec62b done $(date -u +%H:%M:%S) -> $OUT" >&2
echo "-- VALIDATE --" >&2; grep -h "VALIDATE" "$RAW" | sed 's/.*VALIDATE //' | sort | uniq -c >&2
echo "-- RTT flags --" >&2; grep -h "RTT host" "$RAW" | grep -o 'flag=[0-9]* expect=[0-9]* err=[-0-9]*' | sort | uniq -c >&2
echo "-- OPTS --" >&2; grep -ho 'OPTS .*' "$RAW" | sed 's/ host=.*//' | sort | uniq -c >&2
