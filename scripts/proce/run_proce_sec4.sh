#!/usr/bin/env bash
# P-RoCE T3 (2026-09-16): fresh P-RoCE idle, loaded and capacity cells with
# the current harness, so the loaded, idle and rate results can be checked
# for reproduction on P-RoCE.
#
# Single-node adaptation of run_sec62.sh (nvshmem + libs legs) and
# run_sec43.sh (r1, r2, r4): same binaries' flags, same cells.csv / e2.csv
# layout, so plots/paper/summarize_sec41.py-style selectors apply unchanged.
# PE0 = GPU4 + NIC4 (rocep198s0), PE1 = GPU5 + NIC5 (rocep199s0), P2P/SHM
# off, RoCE GID index 3; ranks get disjoint NUMA1 core halves, and CPU
# proxies pin their workers at @CPUBASE@ inside their own half.
# mini-gda is deferred (no RoCE address path); UCCL-EP, MSCCL++ and
# fabric-lib are P-IB-only in the paper and are not run here.
#
#   [LEGS="idle load cap"] [REPS=3] [BGS="0 1 4 16 64"] [ONLY=regex] [DRY=1] scripts/proce/run_proce_sec4.sh
set -uo pipefail
HERE="$(cd "$(dirname "$0")/../.." && pwd)"
cd "$HERE"
source env/proce_env.sh
B1=${B1:-$HOME/proce_bin/b1}
B3=${B3:-$HOME/proce_bin/b3}
REPS=${REPS:-3}
LEGS=${LEGS:-"idle load cap"}
BGS=${BGS:-"0 1 4 16 64"}
STAMP=${STAMP:-$(date -u +%Y%m%dT%H%M%SZ)}
OUT=${OUT:-$HERE/results/proce/t3_sec4/$STAMP}
export PROCE_GPUS=${PROCE_GPUS:-4,5} PROCE_NICS=${PROCE_NICS:-4,5}
export PROCE_CPUS=${PROCE_CPUS:-"56-83,168-195|84-111,196-223"}
PAIRTAG=fal-b200-b:g4n4-g5n5
NICDEVS=(rocep198s0 rocep199s0)

NV=$B1/ibgda_bench; NVI=$B1/ibgda_bench_int; GIN=$B1/gin_bench; MPROXY=$B3/mproxy_bench
IBGDA16="NVSHMEM_IBGDA_NUM_RC_PER_PE=16 NVSHMEM_IB_ENABLE_IBGDA=1"
IBGDA2="NVSHMEM_IBGDA_NUM_RC_PER_PE=2 NVSHMEM_IB_ENABLE_IBGDA=1"
IBRC="NVSHMEM_IB_ENABLE_IBGDA=0 NVSHMEM_REMOTE_TRANSPORT=ibrc"
GDAKI="NCCL_GIN_TYPE=3"
GP1="NCCL_GIN_TYPE=2 NCCL_GIN_PROXY_NTHREADS=1"
MPA="--dev @DEV@ --gid-idx 3 --buf gpu --cpu-base @CPUBASE@"
TUNED="--push plain --inline on --consumed-cache on --producer single --compl gpu"
NVRE='^(latload|rtt|put_lat|wqecost|msgrate|internal_)'
MPCFG() { case $1 in
  T1_R1_B1)   echo "--threads 1 --rings 1 --chain 1";;
  T4_R1_B16)  echo "--threads 4 --rings 1 --chain 16";;
  T4_R32_B16) echo "--threads 4 --rings 32 --chain 16";;
  T8_R32_B16) echo "--threads 8 --rings 32 --chain 16";;
  T1_R32_B1)  echo "--threads 1 --rings 32 --chain 1";;
  T1_R32_B16) echo "--threads 1 --rings 32 --chain 16";;
  T2_R32_B1)  echo "--threads 2 --rings 32 --chain 1";;
  T2_R32_B16) echo "--threads 2 --rings 32 --chain 16";;
  T4_R32_B1)  echo "--threads 4 --rings 32 --chain 1";;
  T8_R32_B1)  echo "--threads 8 --rings 32 --chain 1";;
  esac; }

HDR24="mode,host,transport,bytes,ctas,threads,iters,msgs,ms,mmps,gbps,p50_ns,p99_ns,pe,\
sm_mhz,min_ns,p10_ns,p90_ns,p999_ns,max_ns,mean_ns,p50_first_ns,bg_ctas,bg_mmps"
HDR5="bg_win_mmps,bg_peer_win_mmps,producers_per_queue,queues,queue_slots"
SFX="rep,pair,stack,cfg,leg,cell"
if [[ -z "${DRY:-}" ]]; then
  mkdir -p "$OUT/dumps" "$OUT/cellerr" "$OUT/cellout"
  E2="$OUT/e2.csv";       [[ -s "$E2" ]] || echo "$HDR24,$HDR5,$SFX" > "$E2"
  CELLS="$OUT/cells.csv"; [[ -s "$CELLS" ]] || echo "cell,rep,leg,stack,cfg,mode,bytes,bg,rc,rows,valid,attempts,secs,flags,cmd" > "$CELLS"
  WIRE="$OUT/wire.csv";   [[ -s "$WIRE" ]] || echo "cell,when,host,ibdev,xmit_pkts,rcv_pkts,xmit_data" > "$WIRE"
  RAW="$OUT/raw.log"
fi
CELL=0; REP=0

idle_gpus() {
  local uu; uu=$(nvidia-smi --query-gpu=index,uuid --format=csv,noheader | awk -F', ' -v L=",$PROCE_GPUS," 'index(L, ","$1",") {print $2}')
  ! nvidia-smi --query-compute-apps=gpu_uuid --format=csv,noheader | grep -q -F -f <(echo "$uu")
}
snap() { local d c=/sys/class/infiniband; for d in "${NICDEVS[@]}"; do
  echo "$CELL,$1,$(hostname),$d,$(cat $c/$d/ports/1/counters/port_xmit_packets),$(cat $c/$d/ports/1/counters/port_rcv_packets),$(cat $c/$d/ports/1/counters/port_xmit_data)" >> "$WIRE"; done; }

# cell <leg> <stack> <cfg> <mode> <bytes> <bg> <timeout> <grep-re> -- <cmd...>
# Extra exports via POSTENV="A=1 B=2". @DUMP@ -> per-cell dump path.
cell() {
  local leg=$1 stack=$2 cfg=$3 mode=$4 by=$5 bg=$6 to=$7 re=$8; shift 8; [[ "$1" == "--" ]] && shift
  [[ -n "${ONLY:-}" && ! "$leg/$stack/$cfg/$mode" =~ $ONLY ]] && return 0
  CELL=$((CELL + 1))
  if [[ -n "${DRY:-}" ]]; then echo "c$CELL r$REP $leg/$stack/$cfg/$mode b=$by bg=$bg | ${POSTENV:-} $*"; return 0; fi
  local dump="$OUT/dumps/${leg}_${stack}_${cfg}_${mode}_b${by}_bg${bg}_r${REP}.csv"
  local args=() a; for a in "$@"; do args+=("${a//@DUMP@/$dump}"); done
  local sfx=",$REP,$PAIRTAG,$stack,$cfg,$leg,$CELL"
  echo "### cell=$CELL rep=$REP $leg/$stack/$cfg/$mode b=$by bg=$bg | POSTENV=${POSTENV:-} ${args[*]}" >> "$RAW"
  echo "== c$CELL r$REP $leg $stack $cfg $mode b=$by bg=$bg $(date -u +%H:%M:%S)" >&2
  local w=0; until idle_gpus; do sleep 10; w=$((w + 10)); [[ $w -ge 3600 ]] && break; done
  snap pre
  local t0=$SECONDS attempt rc rows valid flags errf outf
  valid=1; flags=""
  for attempt in 1 2; do
    errf="$OUT/cellerr/c${CELL}_a${attempt}.err"; outf="$OUT/cellout/c${CELL}_a${attempt}.out"
    ( [[ -n "${POSTENV:-}" ]] && eval "export $POSTENV"
      env/proce_launch.sh 2 "$to" "${args[@]}" ) </dev/null > "$outf" 2> "$errf"
    rc=$?
    rows=$(grep -cE "$re" "$outf")
    { echo "--- attempt $attempt rc=$rc rows=$rows"; grep -vE '^\s*$' "$errf" | grep -vE 'NCCL INFO|NVSHMEM INFO' | tail -40; } >> "$RAW"
    grep -qE 'mismatched=[1-9]' "$errf" "$outf" && { valid=0; flags="$flags VALIDATE_FAIL"; }
    grep -q 'GEOM OVERSUBSCRIBED' "$errf" "$outf" && flags="$flags OVERSUB"
    grep -q 'BGREADY timeout' "$errf" "$outf" && { valid=0; flags="$flags BGREADY_TIMEOUT"; }
    grep -q 'error=800' "$errf" "$outf" && { valid=0; flags="$flags ERROR800"; }
    grep -qE '\] ERROR' "$errf" "$outf" && { valid=0; flags="$flags ENGAGEMENT"; }
    [[ $rc -eq 124 ]] && flags="$flags TIMEOUT"
    [[ $rc -ne 0 && $rc -ne 124 ]] && flags="$flags RC$rc"
    if [[ $rows -eq 0 && $attempt -eq 1 && $rc -ne 3 ]]; then
      echo "### EMPTY attempt, retrying" >> "$RAW"; sleep 3; valid=1; flags=""; continue
    fi
    break
  done
  [[ $rows -eq 0 ]] && valid=0
  if [[ $valid -eq 1 ]]; then grep -E "$re" "$outf" | sed "s/\$/$sfx/" >> "$E2"
  else grep -E "$re" "$outf" | sed "s/\$/$sfx/" >> "${E2%.csv}_invalid.csv"; fi
  snap post
  local cmd="${POSTENV:-} ${args[*]}"; cmd=${cmd//,/;}
  echo "$CELL,$REP,$leg,$stack,$cfg,$mode,$by,$bg,$rc,$rows,$valid,$attempt,$((SECONDS - t0)),${flags# },$cmd" >> "$CELLS"
}

# ============================================ idle: tab:oneop P-RoCE column ===
idle_rep() {
  local L=idle NA="--bytes 8 --iters 5000 --boost-ms 200" GA="--bytes 8 --iters 5000 --warmup 1000 --boost-ms 200"
  local I="--bytes 8 --iters 5000 --warmup 500" c
  # NVSHMEM 3.7.2 IBGDA, shipped 2 RC/PE (run_sec62.sh nvshmem leg), + rc16 put_lat
  POSTENV="$IBGDA2" cell $L ibgda rc2_wqecost wqecost 8 0 300 "$NVRE" -- "$NV" --mode wqecost --inflight 1 $NA
  POSTENV="$IBGDA2" cell $L ibgda rc2_p_lat p_lat 8 0 300 '^p_lat' -- "$NV" --mode p_lat $NA
  POSTENV="$IBGDA2" cell $L ibgda rc2_put_lat put_lat 8 0 300 "$NVRE" -- "$NV" --mode put_lat $NA --dump @DUMP@
  POSTENV="$IBGDA2" cell $L ibgda rc2_rtt rtt 8 0 300 "$NVRE" -- "$NV" --mode rtt $NA --dump @DUMP@
  POSTENV="$IBGDA2" cell $L ibgda_int rc2_internal_cost internal_cost 8 0 300 "$NVRE" -- "$NVI" --mode internal_cost --inflight 1 $NA
  POSTENV="$IBGDA2" cell $L ibgda_int rc2_internal_lat internal_lat 8 0 300 "$NVRE" -- "$NVI" --mode internal_lat $NA
  POSTENV="$IBGDA16" cell $L ibgda rc16_put_lat put_lat 8 0 300 "$NVRE" -- "$NV" --mode put_lat $NA
  POSTENV="$IBGDA16" cell $L ibgda rc16_rtt rtt 8 0 300 "$NVRE" -- "$NV" --mode rtt $NA
  # IBRC (same library, IBGDA off); the proxy thread shares the rank's NUMA1 half
  POSTENV="$IBRC" cell $L ibrc wqecost wqecost 8 0 300 "$NVRE" -- "$NV" --mode wqecost --inflight 1 $NA
  POSTENV="$IBRC" cell $L ibrc put_lat put_lat 8 0 300 "$NVRE" -- "$NV" --mode put_lat $NA --dump @DUMP@
  POSTENV="$IBRC" cell $L ibrc rtt rtt 8 0 300 "$NVRE" -- "$NV" --mode rtt $NA --dump @DUMP@
  # NCCL 2.31.2 GDAKI, 1 context (run_sec62.sh libs leg)
  POSTENV="$GDAKI" cell $L gdaki pv_issue issue 8 0 300 '^gin_' -- "$GIN" --mode issue $GA --contexts 1 --putvalue
  POSTENV="$GDAKI" cell $L gdaki pv_putc putc 8 0 300 '^gin_' -- "$GIN" --mode putc $GA --contexts 1 --putvalue --dump @DUMP@
  POSTENV="$GDAKI" cell $L gdaki ptr_issue issue 8 0 300 '^gin_' -- "$GIN" --mode issue $GA --contexts 1
  POSTENV="$GDAKI" cell $L gdaki ptr_putc putc 8 0 300 '^gin_' -- "$GIN" --mode putc $GA --contexts 1 --dump @DUMP@
  POSTENV="$GDAKI" cell $L gdaki ptr_putc_ctr putc_ctr 8 0 300 '^gin_' -- "$GIN" --mode putc_ctr $GA --contexts 1
  POSTENV="$GDAKI" cell $L gdaki rtt rtt 8 0 300 '^gin_' -- "$GIN" --mode rtt $GA --contexts 1 --dump @DUMP@
  [[ $REP -eq 1 ]] && POSTENV="$GDAKI" cell $L gdaki rtt_d50u rtt 8 0 600 '^gin_' -- "$GIN" --mode rtt $GA --contexts 1 --resp-delay-ns 50000
  # NCCL GIN Proxy, 1 worker, shared context (run_sec43.sh r1)
  POSTENV="$GP1" cell $L ginproxy nthr1_ctx1 issue 8 0 300 '^gin_' -- "$GIN" --mode issue $GA --contexts 1
  POSTENV="$GP1" cell $L ginproxy nthr1_ctx1 putc 8 0 300 '^gin_' -- "$GIN" --mode putc $GA --contexts 1 --dump @DUMP@
  POSTENV="$GP1" cell $L ginproxy nthr1_ctx1 putc_ctr 8 0 300 '^gin_' -- "$GIN" --mode putc_ctr $GA --contexts 1
  POSTENV="$GP1" cell $L ginproxy nthr1_ctx1 rtt 8 0 300 '^gin_' -- "$GIN" --mode rtt $GA --contexts 1 --probe-ctx same --probe-scope gpu --dump @DUMP@
  # mini-proxy baseline and tuned (run_sec43.sh r1)
  for c in T1_R1_B1 T4_R32_B16; do
    cell $L mproxy $c issue 8 0 300 '^mproxy_' -- "$MPROXY" $MPA $(MPCFG $c) --mode issue $I
    cell $L mproxy $c putc  8 0 300 '^mproxy_' -- "$MPROXY" $MPA $(MPCFG $c) --mode putc  $I --dump @DUMP@
    cell $L mproxy $c rtt   8 0 300 '^mproxy_' -- "$MPROXY" $MPA $(MPCFG $c) --mode rtt   $I --dump @DUMP@
  done
  cell $L mproxy T1_R1_B1_tuned issue 8 0 300 '^mproxy_' -- "$MPROXY" $MPA $(MPCFG T1_R1_B1) $TUNED --mode issue $I
  cell $L mproxy T1_R1_B1_tuned putc  8 0 300 '^mproxy_' -- "$MPROXY" $MPA $(MPCFG T1_R1_B1) $TUNED --mode putc  $I --dump @DUMP@
  cell $L mproxy T1_R1_B1_tuned rtt   8 0 300 '^mproxy_' -- "$MPROXY" $MPA $(MPCFG T1_R1_B1) $TUNED --mode rtt   $I --dump @DUMP@
  [[ $REP -eq 1 ]] && cell $L mproxy T1_R1_B1 rtt_d50u 8 0 300 '^mproxy_' -- "$MPROXY" $MPA $(MPCFG T1_R1_B1) --mode rtt $I --resp-delay-ns 50000
}

# ======================================= load: fig:latload P-RoCE panel ======
load_rep() {
  local L=load bg LI="--bytes 8 --iters 1000 --warmup 100"
  for bg in $BGS; do
    POSTENV="$IBRC"    cell $L ibrc  default latload 8 $bg 600 "$NVRE" -- "$NV" --mode latload $LI --bg-ctas $bg --bg-both --boost-ms 200 --dump @DUMP@
    POSTENV="$IBGDA16" cell $L ibgda rc16    latload 8 $bg 600 "$NVRE" -- "$NV" --mode latload $LI --bg-ctas $bg --bg-both --boost-ms 200 --dump @DUMP@
    POSTENV="$GP1" cell $L ginproxy nthr1_ctx1_same  latload 8 $bg 600 '^gin_' -- "$GIN" --mode latload $LI --boost-ms 200 --bg-ctas $bg --bg-threads 256 --contexts 1 --probe-ctx same --probe-scope gpu --dump @DUMP@
    POSTENV="$GP1" cell $L ginproxy nthr1_ctx2_other latload 8 $bg 600 '^gin_' -- "$GIN" --mode latload $LI --boost-ms 200 --bg-ctas $bg --bg-threads 256 --contexts 2 --probe-ctx other --dump @DUMP@
    POSTENV="$GDAKI" cell $L gdaki ctx65_t8_other latload 8 $bg 600 '^gin_' -- "$GIN" --mode latload $LI --boost-ms 200 --bg-ctas $bg --bg-threads 8 --contexts 65 --disc 2 --probe-ctx other --dump @DUMP@
    [[ $bg -gt 0 ]] && POSTENV="$GDAKI" cell $L gdaki ctx1_t8_same_gpuscope latload 8 $bg 300 '^gin_' -- "$GIN" --mode latload $LI --boost-ms 200 --bg-ctas $bg --bg-threads 8 --contexts 1 --disc 2 --probe-ctx same --probe-scope gpu --dump @DUMP@
    cell $L mproxy T1_R1_B1_same    latload 8 $bg 600 '^mproxy_' -- "$MPROXY" $MPA $(MPCFG T1_R1_B1)   --mode latload $LI --bg-ctas $bg --probe-ring same  --allow-oversub --dump @DUMP@
    cell $L mproxy T4_R1_B16_same   latload 8 $bg 600 '^mproxy_' -- "$MPROXY" $MPA $(MPCFG T4_R1_B16)  --mode latload $LI --bg-ctas $bg --probe-ring same  --allow-oversub --dump @DUMP@
    cell $L mproxy T4_R32_B16_same  latload 8 $bg 600 '^mproxy_' -- "$MPROXY" $MPA $(MPCFG T4_R32_B16) --mode latload $LI --bg-ctas $bg --probe-ring same  --allow-oversub --dump @DUMP@
    cell $L mproxy T4_R32_B16_other latload 8 $bg 600 '^mproxy_' -- "$MPROXY" $MPA $(MPCFG T4_R32_B16) --mode latload $LI --bg-ctas $bg --probe-ring other --dump @DUMP@
    cell $L mproxy T8_R32_B16_other latload 8 $bg 600 '^mproxy_' -- "$MPROXY" $MPA $(MPCFG T8_R32_B16) --mode latload $LI --bg-ctas $bg --probe-ring other --dump @DUMP@
  done
}

# ========================================== cap: message-rate capacity =======
cap_rep() {
  local L=cap R="--bytes 8 --iters 1000 --warmup 100 --ctas 16 --cta-threads 256" c T
  for c in T1_R32_B1 T1_R32_B16 T2_R32_B1 T2_R32_B16 T4_R32_B1 T4_R32_B16 T8_R32_B1 T8_R32_B16; do
    cell $L mproxy $c msgrate 8 0 300 '^mproxy_' -- "$MPROXY" $MPA $(MPCFG $c) --mode msgrate $R
  done
  for T in 1 2 4; do
    POSTENV="NCCL_GIN_TYPE=2 NCCL_GIN_PROXY_NTHREADS=$T" cell $L ginproxy nthr${T}_ctx4 msgrate 8 0 300 '^gin_' -- "$GIN" --mode msgrate --bytes 8 --iters 1000 --warmup 100 --ctas 16 --threads 256 --contexts 4 --boost-ms 200
  done
  POSTENV="$IBGDA16" cell $L ibgda rc16 msgrate 8 0 300 "$NVRE" -- "$NV" --mode msgrate --bytes 8 --iters 1000 --warmup 100 --ctas 16 --threads 256 --boost-ms 200
  POSTENV="$IBGDA2"  cell $L ibgda rc2  msgrate 8 0 300 "$NVRE" -- "$NV" --mode msgrate --bytes 8 --iters 1000 --warmup 100 --ctas 16 --threads 256 --boost-ms 200
  POSTENV="$IBRC"    cell $L ibrc default msgrate 8 0 300 "$NVRE" -- "$NV" --mode msgrate --bytes 8 --iters 1000 --warmup 100 --ctas 16 --threads 256 --boost-ms 200
  POSTENV="$GDAKI" cell $L gdaki dbagg_ctx16_t32 msgrate 8 0 300 '^gin_' -- "$GIN" --mode msgrate --bytes 8 --iters 1000 --warmup 100 --ctas 16 --threads 32 --contexts 16 --disc 2 --boost-ms 200
}

if [[ -z "${DRY:-}" ]]; then
  {
    echo "stamp=$STAMP host=$(hostname) reps=$REPS legs=$LEGS bgs=$BGS gpus=$PROCE_GPUS nics=$PROCE_NICS cpus=$PROCE_CPUS"
    echo "git=$(git rev-parse --short HEAD) $(git rev-parse --abbrev-ref HEAD) dirty=$(git status --porcelain | wc -l)"
    head -1 /proc/driver/nvidia/version; ${CUDA_HOME:-/usr/local/cuda}/bin/nvcc --version | tail -2
    ~/tools/libs/bin/pip list 2>/dev/null | grep -i nvidia
    echo "gdrcopy: $(ls ${GDRCOPY:-/usr/local/gdrcopy-2.5.2}/lib/libgdrapi.so.2*) $(lsmod | grep gdrdrv)"
    sha256sum "$NV" "$NVI" "$GIN" "$MPROXY"
    cat "$B1"/*.command "$B3"/*.command
    nvidia-smi --query-gpu=index,pci.bus_id,clocks.sm,clocks.max.sm --format=csv,noheader
    nvidia-smi topo -m | head -12
    lscpu | grep -E "Model name|NUMA node"
    for d in "${NICDEVS[@]}"; do p=$(readlink -f /sys/class/infiniband/$d/device)
      echo "$d ${p##*/} numa=$(cat $p/numa_node) rate=$(cat /sys/class/infiniband/$d/ports/1/rate) fw=$(cat /sys/class/infiniband/$d/fw_ver) mtu=$(ibv_devinfo -d $d | awk '/active_mtu/{print $2}')"; done
    env | grep -E '^(NVSHMEM|NCCL|PROCE|OMPI)_' | sort
  } > "$OUT/manifest.txt" 2>&1
  echo "== P-RoCE sec4 reps=$REPS legs=$LEGS -> $OUT $(date -u +%T)" >> "$RAW"
fi
for REP in $(seq 1 "$REPS"); do
  for leg in $LEGS; do ${leg}_rep; done
done
[[ -z "${DRY:-}" ]] && echo "== done $(date -u +%T) cells=$CELL" >> "$RAW"
