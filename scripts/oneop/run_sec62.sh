#!/usr/bin/env bash
# run_sec62.sh -- "the cost of one operation", redone as a mechanism
# benchmark: one pass, one verified GPU-NIC pairing, one NCCL and one NVSHMEM
# version, three columns per stack (issue | put+completion | wait) plus rtt.
#
# What this fixes relative to the earlier one-operation numbers:
#   - the fence table mixed v2 (kolyoz59->60, plain CQE poll) with E1
#     (kolyoz41->58, acquire poll); every row here comes from this one pass;
#   - mini-gda "issue" was 1/(batch-1 message rate); here it is --mode issue;
#   - GDAKI came from two NCCL versions; here it is gin_bench_231f only;
#   - validation could not see a replayed or lost WQE; --stamp on can;
#   - no run recorded which NIC sat on the GPU's PCIe switch; --dev auto does,
#     and the cross-switch cell measures what that placement is worth.
#
# Usage:
#   JOBID=<id> PAIR=kolyoz59,kolyoz60 scripts/oneop/run_sec62.sh            # full pass
#   JOBID=<id> PAIR=kolyoz41,kolyoz58 LEGS="minigda anchors" scripts/oneop/run_sec62.sh
# Legs: minigda anchors placement libs (default: all four).
set -uo pipefail
HERE="$(cd "$(dirname "$0")/../.." && pwd)"
JOBID=${JOBID:-${SLURM_JOB_ID:-}}
PAIR=${PAIR:-kolyoz59,kolyoz60}
REPS=${REPS:-3}
ITERS=${ITERS:-20000}
WARMUP=${WARMUP:-1000}
RTT_ITERS=${RTT_ITERS:-5000}
DEV=${DEV:-auto}                       # mini-gda NIC; "auto" = nearest the GPU
NIC=${NIC:-mlx5_0}                     # explicit NIC for the library stacks
XDEV=${XDEV:-mlx5_4}                   # cross-switch NIC (other socket)
STAMP=${STAMP:-$(date -u +%Y%m%dT%H%M%SZ)}
OUT=${OUT:-$HERE/results/sec62/$STAMP}; mkdir -p "$OUT"
RAW="$OUT/raw.log"
N1=${PAIR%%,*}; N2=${PAIR##*,}
PAIRTAG=${PAIR//,/-}                    # CSV-safe: $PAIR itself contains a comma
LEGS=${LEGS:-"minigda anchors placement libs"}

SRUN="srun ${JOBID:+--jobid=$JOBID} --mpi=pmix -w $PAIR -N2 --ntasks-per-node=1 \
      --gpus-per-task=1 --overlap --export=ALL"
# 2026-09-11: INIT=<node> makes that node rank 0 (the initiator) regardless of
# srun's -w normalisation, via an arbitrary-distribution hostfile (see
# run_ladder.sh). Without INIT the lower-numbered node of the pair is rank 0.
if [[ -n "${INIT:-}" ]]; then
  _TGT=$(echo "${PAIR:-$NODES}" | tr ',' '\n' | grep -v "^$INIT$" | head -1)
  printf '%s\n%s\n' "$INIT" "$_TGT" > "$OUT/hostfile"; export SLURM_HOSTFILE="$OUT/hostfile"
  SRUN="srun ${JOBID:+--jobid=$JOBID} --mpi=pmix -m arbitrary -N2 -n2 --ntasks-per-node=1 --gpus-per-task=1 --overlap --export=ALL"
fi
MGDA=${MGDA:-$HERE/Experiments/mgda_bench}   # override with a staged dir (Lustre stale view on kolyoz59)
GIN=${GIN:-$HERE/Experiments/gin_bench_231f}
NV=${NV:-$HERE/Experiments/ibgda_bench_372}   # 372b = p_lat validator fix (sec62b hygiene)
NVI=${NVI:-$HERE/Experiments/ibgda_bench_int372}
MPROXY=${MPROXY:-$HERE/Experiments/mproxy_bench}

# ---------------------------------------------------------------- outputs ---
MLAT="$OUT/minigda_lat.csv"            # per-iteration samples (lat/issue/rtt)
MHDR="impl,host,mode,uar,fence,sqloc,inline,bytes,iter,dev_ns,wqe_ctr,spins,\
transport,dcts,submitters,db_order,poll_order,sm_mhz,gpu_bdf,nic"
[[ -s "$MLAT" ]] || echo "$MHDR,rep,pair,cell,cfg" > "$MLAT"
LIB="$OUT/lib.csv"                     # aggregated rows from the library benches
LHDR="mode,host,transport,bytes,ctas,threads,iters,msgs,ms,mmps,gbps,p50_ns,p99_ns,pe,\
sm_mhz,min_ns,p10_ns,p90_ns,p999_ns,max_ns,mean_ns,p50_first_ns,bg_ctas,bg_mmps"
[[ -s "$LIB" ]] || echo "$LHDR,rep,pair,stack,cfg" > "$LIB"
WIRE="$OUT/wire.csv"
[[ -s "$WIRE" ]] || echo "cell,rep,pair,stack,cfg,mode,when,host,ibdev,xmit_pkts,rcv_pkts" > "$WIRE"
STGDIR="$OUT/stages"; mkdir -p "$STGDIR"

CELL=0
# Wire bracket: port_xmit_packets / port_rcv_packets on both HCAs of the pair.
# For an 8 B RDMA WRITE with a signalled CQE the expectation per side is
# ~(warmup + iters) packets out and the same number of acks in; a cell whose
# packet delta is far off did not send what it claims to have sent.
snap() {  # snap <when> <rep> <stack> <cfg> <mode> <ibdev>
  local when=$1 rep=$2 stack=$3 cfg=$4 mode=$5 dev=$6
  srun ${JOBID:+--jobid=$JOBID} -w "$PAIR" -N2 --ntasks-per-node=1 --overlap --export=ALL \
    bash -c "echo \"\$(hostname) \$(cat /sys/class/infiniband/$dev/ports/1/counters/port_xmit_packets) \$(cat /sys/class/infiniband/$dev/ports/1/counters/port_rcv_packets)\"" \
    </dev/null 2>/dev/null | while read -r h x r; do
      echo "$CELL,$rep,$PAIRTAG,$stack,$cfg,$mode,$when,$h,$dev,$x,$r" >> "$WIRE"
    done
}

# srun in this allocation intermittently accepts a step and then produces no
# output at all -- the task never reaches MPI_Init. A 20k-iteration mini-gda
# cell otherwise finishes in ~15 s, so a cell that has said nothing for
# MGDA_TO seconds is stalled, not slow: kill it and run it once more rather
# than sitting on a 15-minute timeout. Both attempts are logged, and the
# retry appends nothing if the first attempt did in fact produce rows.
MGDA_TO=${MGDA_TO:-240}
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

# mgda <rep> <cell-name> <cfg> <binary-suffix> -- <args...>
mgda() {
  local rep=$1 name=$2 cfg=$3 bin=$4; shift 4; [[ "$1" == "--" ]] && shift
  CELL=$((CELL + 1))
  local dev="$DEV"; [[ "$cfg" == *xswitch* ]] && dev="$XDEV"
  echo "### cell=$CELL rep=$rep minigda/$name/$cfg | ${MGDA}_$bin $* --dev $dev" >> "$RAW"
  # Bracket the HCA the cell actually uses. The cross-switch cells run on
  # $XDEV, so bracketing $NIC counted the wrong device: in stamp
  # 20260902T125633Z their xmit delta is the ~1.4k background floor, which
  # shows mlx5_0 was idle but is not a count of what mlx5_4 sent.
  local wdev="$dev"; [[ "$wdev" == auto ]] && wdev="$NIC"
  snap pre "$rep" minigda "$cfg" "$name" "$wdev"
  run_retry "$MLAT" "^minigda" ",$rep,$PAIRTAG,$name,$cfg" "$MGDA_TO" -- \
    "${MGDA}_$bin" --dev "$dev" "$@"
  snap post "$rep" minigda "$cfg" "$name" "$wdev"
}

# lib <rep> <stack> <cfg> <timeout> <envfile|-> <grep-re> -- <bin+args...>
lib() {
  local rep=$1 stack=$2 cfg=$3 to=$4 envf=$5 re=$6; shift 6; [[ "$1" == "--" ]] && shift
  CELL=$((CELL + 1))
  echo "### cell=$CELL rep=$rep $stack/$cfg | $*" >> "$RAW"
  snap pre "$rep" "$stack" "$cfg" - "$NIC"
  # POSTENV is applied AFTER the env file: env/nvshmem372_env.sh exports
  # NVSHMEM_IB_ENABLE_IBGDA=1 itself, so an override exported by the caller
  # would be silently undone and the "IBRC" rows would be IBGDA rows.
  ( [[ "$envf" != - ]] && source "$HERE/$envf"
    [[ -n "${POSTENV:-}" ]] && eval "export $POSTENV"
    run_retry "$LIB" "$re" ",$rep,$PAIRTAG,$stack,$cfg" "$to" -- "$@" )
  snap post "$rep" "$stack" "$cfg" - "$NIC"
}

# ------------------------------------------------------------ mini-gda sets ---
# The full ordering matrix. Only the issue column of these reaches the paper
# (the fence table is issue-only: its put+CQE deltas equal its issue deltas).
FENCE_CELLS=${FENCE_CELLS:-"0p0 0p1 1p1 2p1 3p1 4p1 5p1 7p1 8p1 3p3 4p3 5p2 4p2 2p0"}
# The rows that carry the one-operation table: DOCA idiom (headline floor), v2 anchor,
# DeepEP idiom, and the unsafe "none" control.
ANCHORS=${ANCHORS:-"5p2 2p1 4p3 0p0"}
RTT_ANCHORS=${RTT_ANCHORS:-"5p2 2p1"}

L8="--bytes 8 --inline on --iters $ITERS --warmup $WARMUP --stamp on"
L8P="--bytes 8 --inline off --iters $ITERS --warmup $WARMUP --stamp on"

one_rep() {
  local r=$1
  for leg in $LEGS; do
  case "$leg" in
  minigda)
    echo "== rep$r minigda fence matrix (issue + put/CQE) $(date -u +%H:%M:%S)" >&2
    for c in $FENCE_CELLS; do
      mgda "$r" "o$c" inline8 "o$c" -- --mode issue $L8
      mgda "$r" "o$c" inline8 "o$c" -- --mode lat   $L8
    done ;;
  anchors)
    echo "== rep$r anchors: stages, pointer payload, rtt $(date -u +%H:%M:%S)" >&2
    for c in $ANCHORS; do
      # stage decomposition: WQE write | dbrec+doorbell | NIC+wire wait.
      # A no-stages repeat of the same cell ran in the minigda leg, so the
      # cost of the two extra globaltimer reads is visible, not assumed.
      mgda "$r" "o$c" stages8 "o$c" -- --mode lat $L8 --stages on \
           --stages-file "$STGDIR/stages_${PAIRTAG}_o${c}_r${r}.csv"
      mgda "$r" "o$c" ptr8 "o$c" -- --mode issue $L8P
      mgda "$r" "o$c" ptr8 "o$c" -- --mode lat   $L8P
    done
    for c in $RTT_ANCHORS; do
      mgda "$r" "o$c" rtt "o$c" -- --mode rtt --iters $RTT_ITERS --warmup $WARMUP
      # G3: p50 must move by exactly +50 us, else the probe is not a round trip
      mgda "$r" "o$c" rtt_d50u "o$c" -- --mode rtt --iters $RTT_ITERS --warmup $WARMUP \
           --resp-delay-ns 50000
    done ;;
  placement)
    echo "== rep$r placement + direction $(date -u +%H:%M:%S)" >&2
    for c in $RTT_ANCHORS; do
      # cross-switch: the NIC on the other socket from the GPU SLURM gave us
      mgda "$r" "o$c" xswitch_inline8 "o$c" -- --mode issue $L8
      mgda "$r" "o$c" xswitch_inline8 "o$c" -- --mode lat   $L8
      mgda "$r" "o$c" xswitch_rtt     "o$c" -- --mode rtt --iters $RTT_ITERS --warmup $WARMUP
      # reverse direction: srun normalises -w, so --roles swap is the only way
      mgda "$r" "o$c" swap_inline8 "o$c" -- --mode issue $L8 --roles swap
      mgda "$r" "o$c" swap_inline8 "o$c" -- --mode lat   $L8 --roles swap
      mgda "$r" "o$c" swap_rtt     "o$c" -- --mode rtt --iters $RTT_ITERS --warmup $WARMUP --roles swap
    done ;;
  nvshmem)
    # 2026-09-11 (GDAKI-IBRC fairness): the NVSHMEM one-op
    # rows alone -- rc2 (shipped default), rc16 (the throughput configuration)
    # for every mode, and IBRC unpinned / pinned to the NIC's socket (NUMA 0,
    # cpus 8-15) / pinned to the far socket (NUMA 1, cpus 40-47). taskset
    # binds the whole process, so NVSHMEM's proxy thread inherits the mask.
    echo "== rep$r NVSHMEM 3.7.2 IBGDA rc2 / rc16 / IBRC pinned $(date -u +%H:%M:%S)" >&2
    export NVSHMEM_HCA_LIST=$NIC:1
    local NA="--bytes 8 --iters 5000 --boost-ms 200"
    local RC
    for RC in 2 16; do
      ( POSTENV="NVSHMEM_IBGDA_NUM_RC_PER_PE=$RC NVSHMEM_IB_ENABLE_IBGDA=1"
        lib "$r" ibgda rc${RC}_wqecost 300 env/nvshmem372_env.sh "^wqecost" -- "$NV" --mode wqecost --inflight 1 $NA
        lib "$r" ibgda rc${RC}_p_lat   300 env/nvshmem372_env.sh "^p_lat"   -- "$NV" --mode p_lat   $NA
        lib "$r" ibgda rc${RC}_put_lat 300 env/nvshmem372_env.sh "^put_lat" -- "$NV" --mode put_lat $NA
        lib "$r" ibgda rc${RC}_rtt     300 env/nvshmem372_env.sh "^rtt"     -- "$NV" --mode rtt     $NA
        lib "$r" ibgda_int rc${RC}_internal_cost 300 env/nvshmem372_env.sh "^internal_cost" -- "$NVI" --mode internal_cost --inflight 1 $NA
        lib "$r" ibgda_int rc${RC}_internal_lat  300 env/nvshmem372_env.sh "^internal_lat"  -- "$NVI" --mode internal_lat  $NA )
    done
    local PIN
    for PIN in "unpinned:" "numa0:taskset -c 8-15" "numa1:taskset -c 40-47"; do
      local pn=${PIN%%:*} pc=${PIN#*:}
      ( POSTENV="NVSHMEM_IB_ENABLE_IBGDA=0 NVSHMEM_REMOTE_TRANSPORT=ibrc"
        lib "$r" ibrc ${pn}_wqecost 300 env/nvshmem372_env.sh "^wqecost" -- $pc "$NV" --mode wqecost --inflight 1 $NA
        lib "$r" ibrc ${pn}_put_lat 300 env/nvshmem372_env.sh "^put_lat" -- $pc "$NV" --mode put_lat $NA
        lib "$r" ibrc ${pn}_rtt     300 env/nvshmem372_env.sh "^rtt"     -- $pc "$NV" --mode rtt     $NA )
    done
    unset NVSHMEM_HCA_LIST ;;
  libs)
    echo "== rep$r GDAKI $(date -u +%H:%M:%S)" >&2
    export NCCL_GIN_TYPE=3 OMPI_MCA_coll_hcoll_enable=0 NCCL_IB_HCA=$NIC
    local GA="--bytes 8 --iters 5000 --warmup 1000 --boost-ms 200 --contexts 1"
    lib "$r" gdaki pv_issue    300 - "^gin_" -- "$GIN" --mode issue    $GA --putvalue
    lib "$r" gdaki pv_putc     300 - "^gin_" -- "$GIN" --mode putc     $GA --putvalue
    lib "$r" gdaki ptr_putc_ctr 300 - "^gin_" -- "$GIN" --mode putc_ctr $GA
    lib "$r" gdaki ptr_issue   300 - "^gin_" -- "$GIN" --mode issue    $GA
    lib "$r" gdaki ptr_putc    300 - "^gin_" -- "$GIN" --mode putc     $GA
    lib "$r" gdaki rtt         300 - "^gin_" -- "$GIN" --mode rtt      $GA
    lib "$r" gdaki rtt_d50u    600 - "^gin_" -- "$GIN" --mode rtt      $GA --resp-delay-ns 50000
    echo "== rep$r GIN proxy $(date -u +%H:%M:%S)" >&2
    # Both completion primitives are measured on the proxy, as for GDAKI:
    # putc = flushAsync + wait, putc_ctr = counter bundled at put time. (An
    # early read of two stalled cells suggested flush never retires on the
    # proxy path; three repeats show it does, at 8.2-8.5 us, indistinguishable
    # from the counter -- the stalls were the srun step flakiness that
    # run_retry now absorbs.)
    ( export NCCL_GIN_TYPE=2 NCCL_GIN_PROXY_NTHREADS=1
      lib "$r" ginproxy issue    300 - "^gin_" -- "$GIN" --mode issue    $GA
      lib "$r" ginproxy putc     300 - "^gin_" -- "$GIN" --mode putc     $GA
      lib "$r" ginproxy putc_ctr 300 - "^gin_" -- "$GIN" --mode putc_ctr $GA
      lib "$r" ginproxy rtt      300 - "^gin_" -- "$GIN" --mode rtt      $GA )
    unset NCCL_GIN_TYPE NCCL_GIN_PROXY_NTHREADS NCCL_IB_HCA

    echo "== rep$r NVSHMEM 3.7.2 IBGDA, 2 RC/PE (the shipped default) $(date -u +%H:%M:%S)" >&2
    export NVSHMEM_HCA_LIST=$NIC:1
    local NA="--bytes 8 --iters 5000 --boost-ms 200"
    ( POSTENV="NVSHMEM_IBGDA_NUM_RC_PER_PE=2 NVSHMEM_IB_ENABLE_IBGDA=1"
      lib "$r" ibgda rc2_wqecost 300 env/nvshmem372_env.sh "^wqecost" -- "$NV" --mode wqecost --inflight 1 $NA
      lib "$r" ibgda rc2_p_lat   300 env/nvshmem372_env.sh "^p_lat"   -- "$NV" --mode p_lat   $NA
      lib "$r" ibgda rc2_put_lat 300 env/nvshmem372_env.sh "^put_lat" -- "$NV" --mode put_lat $NA
      lib "$r" ibgda rc2_rtt     300 env/nvshmem372_env.sh "^rtt"     -- "$NV" --mode rtt     $NA
      lib "$r" ibgda_int rc2_internal_cost 300 env/nvshmem372_env.sh "^internal_cost" -- "$NVI" --mode internal_cost --inflight 1 $NA
      lib "$r" ibgda_int rc2_internal_lat  300 env/nvshmem372_env.sh "^internal_lat"  -- "$NVI" --mode internal_lat  $NA )
    # 16 RC/PE: put_lat reference for the throughput configuration only --
    # never a one-operation table row.
    ( POSTENV="NVSHMEM_IBGDA_NUM_RC_PER_PE=16 NVSHMEM_IB_ENABLE_IBGDA=1"
      lib "$r" ibgda rc16_put_lat 300 env/nvshmem372_env.sh "^put_lat" -- "$NV" --mode put_lat $NA )

    echo "== rep$r IBRC (same library, IBGDA off) $(date -u +%H:%M:%S)" >&2
    ( POSTENV="NVSHMEM_IB_ENABLE_IBGDA=0 NVSHMEM_REMOTE_TRANSPORT=ibrc"
      lib "$r" ibrc wqecost 300 env/nvshmem372_env.sh "^wqecost" -- "$NV" --mode wqecost --inflight 1 $NA
      lib "$r" ibrc put_lat 300 env/nvshmem372_env.sh "^put_lat" -- "$NV" --mode put_lat $NA
      lib "$r" ibrc rtt     300 env/nvshmem372_env.sh "^rtt"     -- "$NV" --mode rtt     $NA )
    unset NVSHMEM_HCA_LIST

    echo "== rep$r mini-proxy $(date -u +%H:%M:%S)" >&2
    local MA="--dev $NIC --buf gpu --cpu-base 8"
    for CFG in "T1_R1_B1:--threads 1 --rings 1 --chain 1" \
               "T4_R32_B16:--threads 4 --rings 32 --chain 16"; do
      local nm=${CFG%%:*} fl=${CFG#*:}
      lib "$r" mproxy "${nm}_issue" 300 - "^mproxy_" -- "$MPROXY" $MA $fl --mode issue --bytes 8 --iters 5000
      lib "$r" mproxy "${nm}_putc"  300 - "^mproxy_" -- "$MPROXY" $MA $fl --mode putc  --bytes 8 --iters 5000
      lib "$r" mproxy "${nm}_rtt"   300 - "^mproxy_" -- "$MPROXY" $MA $fl --mode rtt   --bytes 8 --iters 5000
    done ;;
  esac
  done
}

# --------------------------------------------------------------- provenance ---
{
  echo "stamp=$STAMP pair=$PAIR jobid=$JOBID reps=$REPS iters=$ITERS warmup=$WARMUP"
  echo "dev=$DEV nic=$NIC xdev=$XDEV legs=$LEGS"
  echo "nvcc: $(nvcc --version | tail -1)"
  echo "gin_bench: $(ls -l --time-style=+%F_%T "$GIN" 2>/dev/null | awk '{print $6,$7}') NCCL 2.31.2"
  echo "nvshmem: 3.7.2 (env/nvshmem372_env.sh)"
  for b in $FENCE_CELLS; do
    echo "mgda_bench_o$b: $(md5sum "${MGDA}_o$b" 2>/dev/null | cut -c1-12)"
  done
} > "$OUT/versions.txt" 2>&1

# G4 SASS gate: every o<D>p<P> binary must contain the store/fence its name
# claims and nothing stronger. This is the "compiled right" check; device
# code is ptxas -O3 regardless of the host -O2.
#
# The sm_90a mnemonics, measured from the built binaries:
#   __threadfence_system()          -> MEMBAR.SC.SYS      (D=1, D=8)
#   __threadfence()                 -> MEMBAR.SC.GPU      (D=3)
#   st.release.sys                  -> MEMBAR.ALL.SYS + STG.E.STRONG.SYS (D=2)
#   st.release.gpu.L1::no_allocate  -> MEMBAR.ALL.GPU + STG.E.STRONG.GPU (D=4)
#   fence.release.gpu / acq_rel.gpu -> MEMBAR.ALL.GPU     (D=5, D=7)
#   st.mmio.relaxed.sys             -> ...MMIO...         (D=5, D=8)
#   ld.acquire.sys (poll)           -> LDG.E.U8.STRONG.SYS(P=1)
#   fence.acq_rel.cta (poll)        -> MEMBAR.ALL.CTA     (P=3)
# D=0/P=0 must show none of them: that is what makes the "none" row the
# unsafe control rather than a differently-compiled safe one.
sass_gate() {
  local f=$1 D=$2 P=$3 s expect got verdict
  s=$(cuobjdump -sass "$f" 2>/dev/null)
  local sc_sys sc_gpu all_sys all_gpu all_cta st_sys st_gpu ld_sys mmio
  sc_sys=$(grep -c 'MEMBAR\.SC\.SYS'            <<<"$s")
  sc_gpu=$(grep -c 'MEMBAR\.SC\.GPU'            <<<"$s")
  all_sys=$(grep -c 'MEMBAR\.ALL\.SYS'          <<<"$s")
  all_gpu=$(grep -c 'MEMBAR\.ALL\.GPU'          <<<"$s")
  all_cta=$(grep -c 'MEMBAR\.ALL\.CTA'          <<<"$s")
  st_sys=$(grep -c 'STG\.E[A-Z0-9.]*\.STRONG\.SYS' <<<"$s")
  st_gpu=$(grep -c 'STG\.E[A-Z0-9.]*\.STRONG\.GPU' <<<"$s")
  ld_sys=$(grep -c 'LDG\.E[A-Z0-9.]*\.STRONG\.SYS' <<<"$s")
  mmio=$(grep -c 'MMIO'                         <<<"$s")
  # required-present / required-absent per cell
  local want_present="" want_absent=""
  case "$D" in
    0) want_absent="sc_sys sc_gpu all_sys all_gpu st_sys st_gpu mmio" ;;
    1) want_present="sc_sys";           want_absent="all_sys st_sys mmio" ;;
    2) want_present="all_sys st_sys";   want_absent="sc_sys mmio" ;;
    3) want_present="sc_gpu";           want_absent="sc_sys all_sys st_sys mmio" ;;
    4) want_present="all_gpu st_gpu";   want_absent="sc_sys all_sys st_sys mmio" ;;
    5) want_present="all_gpu mmio";     want_absent="sc_sys all_sys st_sys st_gpu" ;;
    7) want_present="all_gpu";          want_absent="sc_sys all_sys st_sys st_gpu mmio" ;;
    8) want_present="sc_sys mmio";      want_absent="all_sys st_sys st_gpu" ;;
  esac
  case "$P" in
    0) want_absent="$want_absent ld_sys all_cta" ;;
    1) want_present="$want_present ld_sys";  want_absent="$want_absent all_cta" ;;
    2) want_absent="$want_absent ld_sys all_cta" ;;
    3) want_present="$want_present all_cta"; want_absent="$want_absent ld_sys" ;;
  esac
  verdict=PASS
  for k in $want_present; do [[ ${!k} -gt 0 ]] || verdict="FAIL(missing $k)"; done
  for k in $want_absent;  do [[ ${!k} -eq 0 ]] || verdict="FAIL(extra $k=${!k})"; done
  printf "%-6s D=%s P=%s  SC.SYS=%-3s SC.GPU=%-3s ALL.SYS=%-3s ALL.GPU=%-3s ALL.CTA=%-3s \
ST.SYS=%-3s ST.GPU=%-3s LD.SYS=%-3s MMIO=%-3s  %s\n" \
    "$(basename "$f" | sed 's/mgda_bench_//')" "$D" "$P" \
    "$sc_sys" "$sc_gpu" "$all_sys" "$all_gpu" "$all_cta" \
    "$st_sys" "$st_gpu" "$ld_sys" "$mmio" "$verdict"
}
{
  echo "G4 SASS gate -- sm_90a, $(nvcc --version | tail -1)"
  for b in $FENCE_CELLS; do
    f="${MGDA}_o$b"; [[ -x "$f" ]] || { echo "MISSING $f"; continue; }
    sass_gate "$f" "${b%%p*}" "${b##*p}"
  done
} > "$OUT/sass_gate.txt" 2>&1

# Topology, once per node: the pairing every row in this stamp ran on.
for h in $N1 $N2; do
  srun ${JOBID:+--jobid=$JOBID} -w "$h" -N1 -n1 --overlap --export=ALL bash -c '
    echo "== $(hostname)"; nvidia-smi topo -m 2>/dev/null
    echo "-- gpu bdf"; nvidia-smi --query-gpu=index,pci.bus_id --format=csv,noheader
    echo "-- ib devices"
    for d in /sys/class/infiniband/*; do
      n=$(basename $d); p=$(readlink -f $d/device)
      echo "$n ${p##*/} numa=$(cat $p/numa_node 2>/dev/null) \
speed=$(cat $p/current_link_speed 2>/dev/null) width=$(cat $p/current_link_width 2>/dev/null) \
lid=$(cat $d/ports/1/lid 2>/dev/null) rate=$(cat $d/ports/1/rate 2>/dev/null) \
fw=$(cat $d/fw_ver 2>/dev/null) path=$p"
    done' </dev/null > "$OUT/topo_$h.txt" 2>&1
done

echo "== sec62 pair=$PAIR reps=$REPS -> $OUT" >&2
for r in $(seq 1 "$REPS"); do            # repeats are the OUTER loop
  echo "===== REP $r/$REPS $(date -u +%H:%M:%S) =====" >&2
  one_rep "$r"
done
echo "===== sec62 done $(date -u +%H:%M:%S) -> $OUT" >&2
echo "-- VALIDATE --" >&2; grep -h "VALIDATE" "$RAW" | sed 's/.*stamp=/stamp=/' | sort | uniq -c >&2
echo "-- RTT flags --" >&2; grep -h "RTT host" "$RAW" | grep -o 'flag=[0-9]* expect=[0-9]* err=[-0-9]*' | sort | uniq -c >&2
echo "-- placement --" >&2; grep -ho 'gpu=[^ ]* nic=[^ ]* [^ ]*' "$RAW" | sort | uniq -c >&2
