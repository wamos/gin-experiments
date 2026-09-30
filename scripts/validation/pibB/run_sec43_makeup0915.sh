#!/usr/bin/env bash
# run_sec43.sh -- campaign runner for the proxy design-space measurements,
# P-IB pair kolyoz41<->kolyoz59, 2026-09-10.
#
# Legs: r1 idle latency | r2 loaded RTT + queue controls
# | r3 GPU-CPU handoff | r4 message capacity + tradeoff | r5 payload sweep.
# Repeats are the OUTER loop (REPS=3). Every cell: bounded timeout, one retry
# on an empty srun step (the pmix stall), exit code + row count + VALIDATE
# verdict recorded in cells.csv, stderr kept per cell, wire counters bracketed,
# per-sample dumps for latency cells. Rows whose cell failed validation go to
# *_invalid.csv, never into the main CSVs.
#
# Binaries come from $BIN (default ~/sec43bin): the rebuilt-from-reviewed-source
# set staged there on 2026-09-10 (md5s in $BIN/MD5SUMS; provenance in
# Experiments/build_sec43*.log). kolyoz59's Lustre client served a stale view
# of Experiments/ that day, hence the staging directory.
#
# Usage: JOBID=<id> PAIR=kolyoz41,kolyoz59 LEGS="r1 r2" REPS=3 scripts/proxies/run_sec43.sh
set -uo pipefail
HERE=${SEC43_HERE:-$(cd "$(dirname "$0")/../../.." && pwd)}  # repo root: sources env/, writes results/; copy for the 2026-09-15 makeup
JOBID=${JOBID:-${SLURM_JOB_ID:-}}
PAIR=${PAIR:-kolyoz41,kolyoz59}
REPS=${REPS:-3}
LEGS=${LEGS:-"r1 r2 r3 r4 r5"}
BIN=${BIN:-$HOME/sec43bin}
NIC=${NIC:-mlx5_0}
BGS=${BGS:-"0 1 4 16 64"}
BYTES=${BYTES:-"8 64 512 2048 7168 8192 32768 131072 524288 1048576"}
STAMP=${STAMP:-$(date -u +%Y%m%dT%H%M%SZ)}
OUT=${OUT:-$HERE/results/sec43/$STAMP}; mkdir -p "$OUT/dumps" "$OUT/cellerr"
RAW="$OUT/raw.log"
N1=${PAIR%%,*}; N2=${PAIR##*,}; PAIRTAG=${PAIR//,/-}
SRUN="srun ${JOBID:+--jobid=$JOBID} --mpi=pmix -w $PAIR -N2 --ntasks-per-node=1 \
      --gpus-per-task=1 --overlap --export=ALL"
# 2026-09-11: INIT=<node> makes that node rank 0 (the initiator) regardless of
# srun's -w normalisation (hostfile + -m arbitrary, as in run_sec62.sh).
# HOSTS is the rank-ordered pair for fabric-lib's --hosts (rank 0 listens).
HOSTS=$PAIR
if [[ -n "${INIT:-}" ]]; then
  _TGT=$(echo "$PAIR" | tr ',' '\n' | grep -v "^$INIT$" | head -1)
  printf '%s\n%s\n' "$INIT" "$_TGT" > "$OUT/hostfile"; export SLURM_HOSTFILE="$OUT/hostfile"
  SRUN="srun ${JOBID:+--jobid=$JOBID} --mpi=pmix -m arbitrary -N2 -n2 --ntasks-per-node=1 --gpus-per-task=1 --overlap --export=ALL"
  HOSTS="$INIT,$_TGT"
fi

MGDA=${MGDA:-$BIN/mgda_bench_o5p2}
MTAG=${MTAG:-o5p2}   # label for the mini-gda rows (set with MGDA when staging another build)
GIN=$BIN/gin_bench_231s
NV=$BIN/ibgda_bench_372s
MPROXY=${MPROXY:-$BIN/mproxy_bench}
FAB=$BIN/fabriclib_native_bin
UCCL() { echo "$BIN/ucclep_bench_T$1"; }
MSC=$BIN/mscclpp_bench
MSCT=$BIN/mscclpp_bench_tuned

# ---------------------------------------------------------------- outputs ---
HDR24="mode,host,transport,bytes,ctas,threads,iters,msgs,ms,mmps,gbps,p50_ns,p99_ns,pe,\
sm_mhz,min_ns,p10_ns,p90_ns,p999_ns,max_ns,mean_ns,p50_first_ns,bg_ctas,bg_mmps"
HDR5="bg_win_mmps,bg_peer_win_mmps,producers_per_queue,queues,queue_slots"
SFX="rep,pair,stack,cfg,leg,cell"
E2="$OUT/e2.csv";      [[ -s "$E2" ]] || echo "$HDR24,$HDR5,$SFX" > "$E2"
MG="$OUT/minigda_lat.csv"
[[ -s "$MG" ]] || echo "impl,host,mode,uar,fence,sqloc,inline,bytes,iter,dev_ns,wqe_ctr,spins,\
transport,dcts,submitters,db_order,poll_order,sm_mhz,gpu_bdf,nic,$SFX" > "$MG"
MGR="$OUT/minigda_rate.csv"
[[ -s "$MGR" ]] || echo "impl,host,mode,uar,fence,sqloc,inline,bytes,qps,posts,batch,elapsed_ns,mops,\
sm_mhz,transport,dcts,submitters,db_order,poll_order,gpu_bdf,nic,$SFX" > "$MGR"
CELLS="$OUT/cells.csv"
[[ -s "$CELLS" ]] || echo "cell,rep,leg,stack,cfg,mode,bytes,bg,rc,rows,valid,attempts,secs,flags,cmd" > "$CELLS"
WIRE="$OUT/wire.csv"
[[ -s "$WIRE" ]] || echo "cell,when,host,ibdev,xmit_pkts,rcv_pkts,xmit_data" > "$WIRE"

CELL=${CELL0:-0}; REP=0
snap() {  # snap <when>
  local when=$1
  srun ${JOBID:+--jobid=$JOBID} -w "$PAIR" -N2 --ntasks-per-node=1 --overlap --export=ALL \
    bash -c "d=/sys/class/infiniband/$NIC/ports/1/counters; echo \"\$(hostname) \$(cat \$d/port_xmit_packets) \$(cat \$d/port_rcv_packets) \$(cat \$d/port_xmit_data)\"" \
    </dev/null 2>/dev/null | while read -r h x r xd; do
      echo "$CELL,$when,$h,$NIC,$x,$r,$xd" >> "$WIRE"
    done
}

# cell <leg> <stack> <cfg> <mode> <bytes> <bg> <timeout> <envfile|-> <grep-re> <outcsv> -- <cmd...>
# Extra exports via POSTENV="A=1 B=2" (applied AFTER the env file, see run_sec62.sh).
# A literal @DUMP@ in the args is replaced by the per-cell dump path.
cell() {
  local leg=$1 stack=$2 cfg=$3 mode=$4 by=$5 bg=$6 to=$7 envf=$8 re=$9 ocsv=${10}; shift 10; [[ "$1" == "--" ]] && shift
  # ONLY='<regex>' restricts the run to cells whose "leg/stack/cfg/mode" matches (smoke tests, makeups)
  [[ -n "${ONLY:-}" && ! "$leg/$stack/$cfg/$mode" =~ $ONLY ]] && return 0
  CELL=$((CELL + 1))
  local dump="$OUT/dumps/${leg}_${stack}_${cfg}_${mode}_b${by}_bg${bg}_r${REP}.csv"
  local args=() a; for a in "$@"; do args+=("${a//@DUMP@/$dump}"); done
  local sfx=",$REP,$PAIRTAG,$stack,$cfg,$leg,$CELL"
  echo "### cell=$CELL rep=$REP t_start=$(date -u +%s) $leg/$stack/$cfg/$mode b=$by bg=$bg | POSTENV=${POSTENV:-} ${args[*]}" >> "$RAW"
  echo "== c$CELL r$REP $leg $stack $cfg $mode b=$by bg=$bg $(date -u +%H:%M:%S)" >&2
  snap pre
  local t0=$SECONDS attempt rc rows valid flags tmp errf
  tmp=$(mktemp); valid=1; flags=""
  for attempt in 1 2; do
    errf="$OUT/cellerr/c${CELL}_a${attempt}.err"
    # 2026-09-15 (BIG-RERUN): [boost] lines (bench_boost.cuh, printed before MPI/NVSHMEM init) do not count as output
    # for the watchdog or the empty-attempt retry. 2026-09-11: stall watchdog. On the 58<->59 hostfile pair a few percent of
    # steps never reach main (pmix stall) and print nothing; waiting the full
    # cell timeout for each of them costs hours. If stderr is still empty after
    # STALL_S seconds the step is killed and the retry below takes over.
    ( [[ "$envf" != - ]] && source "$HERE/$envf"
      [[ -n "${POSTENV:-}" ]] && eval "export $POSTENV"
      timeout "$to" $SRUN "${args[@]}" </dev/null 2>"$errf" & tp=$!
      ( w=0; while kill -0 $tp 2>/dev/null; do sleep 2; w=$((w + 2))
          if [[ $w -ge $(( ${STALL_S:-90} > 150 ? ${STALL_S:-90} : 150 )) ]] && ! grep -qvE '^\[boost\]' "$errf" 2>/dev/null; then kill $tp 2>/dev/null; break; fi
        done ) &
      wait $tp ) | grep -E "$re" > "$tmp"
    rc=${PIPESTATUS[0]}
    rows=$(wc -l < "$tmp")
    { echo "--- attempt $attempt rc=$rc rows=$rows"; cat "$errf"; } >> "$RAW"
    grep -q 'mismatched=[1-9]' "$errf" && { valid=0; flags="$flags VALIDATE_FAIL"; }
    grep -q 'GEOM OVERSUBSCRIBED' "$errf" && flags="$flags OVERSUB"
    grep -q 'BGREADY timeout' "$errf" && { valid=0; flags="$flags BGREADY_TIMEOUT"; }
    [[ $rc -eq 124 ]] && flags="$flags TIMEOUT"
    [[ $rc -ne 0 && $rc -ne 124 ]] && flags="$flags RC$rc"
    # retry only the "step produced nothing at all" case (srun stall) once
    # "nothing at all" = no line that is not srun/slurmstepd chatter (the kill
    # after a stall writes "srun: forcing job termination" lines into errf).
    if [[ $rows -eq 0 && $rc -ne 3 && $rc -ne 4 && $rc -ne 5 && $attempt -eq 1 ]] && ! grep -qvE '^(srun|slurmstepd|\[boost\])' "$errf"; then
      echo "### EMPTY attempt (no output at all, timeout ${to}s), retrying" >> "$RAW"; sleep 3; continue
    fi
    break
  done
  [[ $rows -eq 0 ]] && valid=0
  if [[ $valid -eq 1 ]]; then sed "s/\$/$sfx/" "$tmp" >> "$ocsv"
  else sed "s/\$/$sfx/" "$tmp" >> "${ocsv%.csv}_invalid.csv"; fi
  rm -f "$tmp"
  snap post
  local cmd="${args[*]}"; cmd=${cmd//,/;}
  echo "$CELL,$REP,$leg,$stack,$cfg,$mode,$by,$bg,$rc,$rows,$valid,$attempt,$((SECONDS - t0)),${flags# },${POSTENV:-} $cmd" >> "$CELLS"
}

# ------------------------------------------------------------ stack shorthands
GINENV="OMPI_MCA_coll_hcoll_enable=0 NCCL_IB_HCA=$NIC"
NVF=env/nvshmem372_env.sh
IBGDA_ENV="NVSHMEM_HCA_LIST=$NIC:1 NVSHMEM_IBGDA_NUM_RC_PER_PE=16 NVSHMEM_IB_ENABLE_IBGDA=1"
IBRC_ENV="NVSHMEM_HCA_LIST=$NIC:1 NVSHMEM_IB_ENABLE_IBGDA=0 NVSHMEM_REMOTE_TRANSPORT=ibrc"
FABF=Experiments/fabriclib_native/env.sh
MPA="--dev $NIC --buf gpu --cpu-base 8"
TUNED="--push plain --inline on --consumed-cache on --producer single --compl gpu"
NVRE='^(latload|rtt|put_lat|wqecost|msgrate|internal_)'
MPCFG() { case $1 in  # name -> flags
  T1_R1_B1)  echo "--threads 1 --rings 1 --chain 1";;
  T1_R8_B1)  echo "--threads 1 --rings 8 --chain 1";;
  T1_R8_B16) echo "--threads 1 --rings 8 --chain 16";;
  T4_R1_B16) echo "--threads 4 --rings 1 --chain 16";;
  T4_R32_B16) echo "--threads 4 --rings 32 --chain 16";;
  T8_R32_B16) echo "--threads 8 --rings 32 --chain 16";;
  T2_R32_B1)  echo "--threads 2 --rings 32 --chain 1";;
  T2_R32_B16) echo "--threads 2 --rings 32 --chain 16";;
  T1_R32_B1)  echo "--threads 1 --rings 32 --chain 1";;
  T1_R32_B16) echo "--threads 1 --rings 32 --chain 16";;
  T4_R32_B1)  echo "--threads 4 --rings 32 --chain 1";;
  T8_R32_B1)  echo "--threads 8 --rings 32 --chain 1";;
  esac; }
ctas_for()   { local by=$1; if [ "$by" -le 2048 ]; then echo 16; elif [ "$by" -le 32768 ]; then echo 4; else echo 1; fi; }
riters_for() { local by=$1; if [ "$by" -le 2048 ]; then echo 1000; elif [ "$by" -le 32768 ]; then echo 200; else echo 100; fi; }

# =============================================================== R1: idle ====
r1_rep() {
  local L=r1 I="--bytes 8 --iters 5000 --warmup 500"
  # mini-gda reference row (DOCA idiom o5p2) -- issue / put+CQE / rtt
  cell $L minigda $MTAG issue 8 0 240 - '^minigda' "$MG" -- "$MGDA" --dev auto --mode issue --bytes 8 --inline on --iters 20000 --warmup 1000 --stamp on
  cell $L minigda $MTAG lat   8 0 240 - '^minigda' "$MG" -- "$MGDA" --dev auto --mode lat   --bytes 8 --inline on --iters 20000 --warmup 1000 --stamp on
  cell $L minigda $MTAG rtt   8 0 240 - '^minigda' "$MG" -- "$MGDA" --dev auto --mode rtt --iters 5000 --warmup 1000
  [[ $REP -eq 1 ]] && cell $L minigda $MTAG rtt_d50u 8 0 240 - '^minigda' "$MG" -- "$MGDA" --dev auto --mode rtt --iters 5000 --warmup 1000 --resp-delay-ns 50000
  # NVSHMEM IBGDA, fixed 16-RC pool (the R2 pool), and IBRC
  POSTENV="$IBGDA_ENV" cell $L ibgda rc16 wqecost 8 0 300 $NVF "$NVRE" "$E2" -- "$NV" --mode wqecost --inflight 1 --bytes 8 --iters 5000 --boost-ms 200
  POSTENV="$IBGDA_ENV" cell $L ibgda rc16 put_lat 8 0 300 $NVF "$NVRE" "$E2" -- "$NV" --mode put_lat --bytes 8 --iters 5000 --boost-ms 200 --dump @DUMP@
  POSTENV="$IBGDA_ENV" cell $L ibgda rc16 rtt     8 0 300 $NVF "$NVRE" "$E2" -- "$NV" --mode rtt     --bytes 8 --iters 5000 --boost-ms 200 --dump @DUMP@
  POSTENV="$IBRC_ENV"  cell $L ibrc default wqecost 8 0 300 $NVF "$NVRE" "$E2" -- "$NV" --mode wqecost --inflight 1 --bytes 8 --iters 5000 --boost-ms 200
  POSTENV="$IBRC_ENV"  cell $L ibrc default put_lat 8 0 300 $NVF "$NVRE" "$E2" -- "$NV" --mode put_lat --bytes 8 --iters 5000 --boost-ms 200 --dump @DUMP@
  POSTENV="$IBRC_ENV"  cell $L ibrc default rtt     8 0 300 $NVF "$NVRE" "$E2" -- "$NV" --mode rtt     --bytes 8 --iters 5000 --boost-ms 200 --dump @DUMP@
  # NCCL GDAKI: idle cells on the R2 pool (65 contexts, probe on ctx 64) + the 1-context reference
  local GA="--bytes 8 --iters 5000 --warmup 1000 --boost-ms 200"
  POSTENV="NCCL_GIN_TYPE=3 $GINENV" cell $L gdaki ctx65 pv_issue  8 0 300 - '^gin_' "$E2" -- "$GIN" --mode issue $GA --putvalue --contexts 65 --lat-ctx 64
  POSTENV="NCCL_GIN_TYPE=3 $GINENV" cell $L gdaki ctx65 pv_putc   8 0 300 - '^gin_' "$E2" -- "$GIN" --mode putc  $GA --putvalue --contexts 65 --lat-ctx 64 --dump @DUMP@
  POSTENV="NCCL_GIN_TYPE=3 $GINENV" cell $L gdaki ctx65 ptr_issue 8 0 300 - '^gin_' "$E2" -- "$GIN" --mode issue $GA --contexts 65 --lat-ctx 64
  POSTENV="NCCL_GIN_TYPE=3 $GINENV" cell $L gdaki ctx65 ptr_putc  8 0 300 - '^gin_' "$E2" -- "$GIN" --mode putc  $GA --contexts 65 --lat-ctx 64 --dump @DUMP@
  POSTENV="NCCL_GIN_TYPE=3 $GINENV" cell $L gdaki ctx65 rtt       8 0 300 - '^gin_' "$E2" -- "$GIN" --mode rtt   $GA --contexts 65 --probe-ctx other --dump @DUMP@
  POSTENV="NCCL_GIN_TYPE=3 $GINENV" cell $L gdaki ctx1  rtt       8 0 300 - '^gin_' "$E2" -- "$GIN" --mode rtt   $GA --contexts 1 --dump @DUMP@
  [[ $REP -eq 1 ]] && POSTENV="NCCL_GIN_TYPE=3 $GINENV" cell $L gdaki ctx65 rtt_d50u 8 0 600 - '^gin_' "$E2" -- "$GIN" --mode rtt $GA --contexts 65 --probe-ctx other --resp-delay-ns 50000
  # NCCL GIN Proxy (1 worker): shared-context series idle (ctx1) + private control (ctx2)
  local GP="NCCL_GIN_TYPE=2 NCCL_GIN_PROXY_NTHREADS=1 $GINENV"
  POSTENV="$GP" cell $L ginproxy nthr1_ctx1 issue    8 0 300 - '^gin_' "$E2" -- "$GIN" --mode issue    $GA --contexts 1
  POSTENV="$GP" cell $L ginproxy nthr1_ctx1 putc     8 0 300 - '^gin_' "$E2" -- "$GIN" --mode putc     $GA --contexts 1 --dump @DUMP@
  POSTENV="$GP" cell $L ginproxy nthr1_ctx1 putc_ctr 8 0 300 - '^gin_' "$E2" -- "$GIN" --mode putc_ctr $GA --contexts 1 --dump @DUMP@
  POSTENV="$GP" cell $L ginproxy nthr1_ctx1 rtt      8 0 300 - '^gin_' "$E2" -- "$GIN" --mode rtt      $GA --contexts 1 --probe-ctx same --probe-scope gpu --dump @DUMP@
  POSTENV="$GP" cell $L ginproxy nthr1_ctx2 rtt      8 0 300 - '^gin_' "$E2" -- "$GIN" --mode rtt      $GA --contexts 2 --probe-ctx other --dump @DUMP@
  # mini-proxy: the R2/R4 geometries as shipped + the tuned handoff
  local c
  for c in T1_R1_B1 T4_R1_B16 T4_R32_B16 T8_R32_B16 T1_R8_B1 T1_R8_B16; do
    cell $L mproxy $c issue 8 0 300 - '^mproxy_' "$E2" -- "$MPROXY" $MPA $(MPCFG $c) --mode issue $I
    cell $L mproxy $c putc  8 0 300 - '^mproxy_' "$E2" -- "$MPROXY" $MPA $(MPCFG $c) --mode putc  $I --dump @DUMP@
    cell $L mproxy $c rtt   8 0 300 - '^mproxy_' "$E2" -- "$MPROXY" $MPA $(MPCFG $c) --mode rtt   $I --dump @DUMP@
  done
  cell $L mproxy T1_R1_B1_tuned issue 8 0 300 - '^mproxy_' "$E2" -- "$MPROXY" $MPA $(MPCFG T1_R1_B1) $TUNED --mode issue $I
  cell $L mproxy T1_R1_B1_tuned putc  8 0 300 - '^mproxy_' "$E2" -- "$MPROXY" $MPA $(MPCFG T1_R1_B1) $TUNED --mode putc  $I --dump @DUMP@
  cell $L mproxy T1_R1_B1_tuned rtt   8 0 300 - '^mproxy_' "$E2" -- "$MPROXY" $MPA $(MPCFG T1_R1_B1) $TUNED --mode rtt   $I --dump @DUMP@
  [[ $REP -eq 1 ]] && cell $L mproxy T1_R1_B1 rtt_d50u 8 0 300 - '^mproxy_' "$E2" -- "$MPROXY" $MPA $(MPCFG T1_R1_B1) --mode rtt $I --resp-delay-ns 50000
  # UCCL-EP
  local T
  for T in 1 2 4 8; do
    POSTENV="UCCL_IB_HCA=$NIC" cell $L ucclep T${T}_C8 issue 8 0 300 - '^ucclep_' "$E2" -- "$(UCCL $T)" --mode issue $I
    POSTENV="UCCL_IB_HCA=$NIC" cell $L ucclep T${T}_C8 putc  8 0 300 - '^ucclep_' "$E2" -- "$(UCCL $T)" --mode putc  $I --dump @DUMP@
    POSTENV="UCCL_IB_HCA=$NIC" cell $L ucclep T${T}_C8 rtt   8 0 300 - '^ucclep_' "$E2" -- "$(UCCL $T)" --mode rtt   $I --dump @DUMP@
  done
  # MSCCL++ original and const-ref patched
  local S B nm
  for B in "$MSC:mscclpp" "$MSCT:mscclppt"; do nm=${B#*:}; B=${B%%:*}
    for S in 1 2 4 8; do
      POSTENV="MSCCLPP_DEBUG=WARN" cell $L $nm svc$S issue 8 0 300 - '^mscclpp_' "$E2" -- "$B" --services $S --fifo-size 2048 --mode issue $I
      POSTENV="MSCCLPP_DEBUG=WARN" cell $L $nm svc$S putc  8 0 300 - '^mscclpp_' "$E2" -- "$B" --services $S --fifo-size 2048 --mode putc  $I --dump @DUMP@
      POSTENV="MSCCLPP_DEBUG=WARN" cell $L $nm svc$S rtt   8 0 300 - '^mscclpp_' "$E2" -- "$B" --services $S --fifo-size 2048 --mode rtt   $I --dump @DUMP@
    done
  done
  # fabric-lib, native Rust: CPU-side submission, put+completion (atomic / callback), rtt (counter / callback)
  local FA="--hosts $HOSTS --bytes 8 --iters 5000 --warmup 500"
  cell $L fabriclib dom1 issue 8 0 300 $FABF '^fabriclib_' "$E2" -- "$FAB" --mode issue $FA --dump @DUMP@
  cell $L fabriclib dom1 putc  8 0 300 $FABF '^fabriclib_' "$E2" -- "$FAB" --mode putc  $FA --dump @DUMP@
  cell $L fabriclib dom1_cb putc 8 0 300 $FABF '^fabriclib_' "$E2" -- "$FAB" --mode putc $FA --compl callback --dump @DUMP@
  cell $L fabriclib dom1 rtt   8 0 300 $FABF '^fabriclib_' "$E2" -- "$FAB" --mode rtt   $FA --notify counter --dump @DUMP@
  cell $L fabriclib dom1_cb rtt 8 0 300 $FABF '^fabriclib_' "$E2" -- "$FAB" --mode rtt  $FA --notify callback --dump @DUMP@
  [[ $REP -eq 1 ]] && cell $L fabriclib dom1 rtt_d50u 8 0 300 $FABF '^fabriclib_' "$E2" -- "$FAB" --mode rtt $FA --resp-delay-ns 50000
}

# ============================================================ R2: loaded RTT =
r2_rep() {
  local L=r2 bg
  for bg in $BGS; do
    local LI="--bytes 8 --iters 1000 --warmup 100"
    # NVSHMEM IBRC shared ring / IBGDA fixed 16-RC pool; both endpoints load (--bg-both)
    POSTENV="$IBRC_ENV"  cell $L ibrc  default latload 8 $bg 600 $NVF "$NVRE" "$E2" -- "$NV" --mode latload $LI --bg-ctas $bg --bg-both --boost-ms 200 --dump @DUMP@
    POSTENV="$IBGDA_ENV" cell $L ibgda rc16    latload 8 $bg 600 $NVF "$NVRE" "$E2" -- "$NV" --mode latload $LI --bg-ctas $bg --bg-both --boost-ms 200 --dump @DUMP@
    # GIN Proxy: shared context (GPU-scope probe) and private-context control
    local GP="NCCL_GIN_TYPE=2 NCCL_GIN_PROXY_NTHREADS=1 $GINENV"
    POSTENV="$GP" cell $L ginproxy nthr1_ctx1_same  latload 8 $bg 600 - '^gin_' "$E2" -- "$GIN" --mode latload $LI --boost-ms 200 --bg-ctas $bg --bg-threads 256 --contexts 1 --probe-ctx same --probe-scope gpu --dump @DUMP@
    POSTENV="$GP" cell $L ginproxy nthr1_ctx2_other latload 8 $bg 600 - '^gin_' "$E2" -- "$GIN" --mode latload $LI --boost-ms 200 --bg-ctas $bg --bg-threads 256 --contexts 2 --probe-ctx other --dump @DUMP@
    # GDAKI: private context per CTA from a FIXED 65-context pool (probe on ctx 64), 8 thr/CTA, db aggregation
    POSTENV="NCCL_GIN_TYPE=3 $GINENV" cell $L gdaki ctx65_t8_other latload 8 $bg 600 - '^gin_' "$E2" -- "$GIN" --mode latload $LI --boost-ms 200 --bg-ctas $bg --bg-threads 8 --contexts 65 --disc 2 --probe-ctx other --dump @DUMP@
    # optional shared-context GDAKI control with the GPU-scope probe (only valid with the fix); rep 1, bounded
    [[ $REP -eq 1 && $bg -gt 0 ]] && POSTENV="NCCL_GIN_TYPE=3 $GINENV" cell $L gdaki ctx1_t8_same_gpuscope latload 8 $bg 180 - '^gin_' "$E2" -- "$GIN" --mode latload $LI --boost-ms 200 --bg-ctas $bg --bg-threads 8 --contexts 1 --disc 2 --probe-ctx same --probe-scope gpu --dump @DUMP@
    # mini-proxy: shared ring T1/R1 (>1024 producers at >=4 CTAs: atomic reservation is deadlock-free, allowed and logged),
    # T4 shared-ring control, T4/R32 private ring, T8/R32 private ring tail check
    cell $L mproxy T1_R1_B1_same   latload 8 $bg 600 - '^mproxy_' "$E2" -- "$MPROXY" $MPA $(MPCFG T1_R1_B1)   --mode latload $LI --bg-ctas $bg --probe-ring same  --allow-oversub --dump @DUMP@
    cell $L mproxy T4_R1_B16_same  latload 8 $bg 600 - '^mproxy_' "$E2" -- "$MPROXY" $MPA $(MPCFG T4_R1_B16)  --mode latload $LI --bg-ctas $bg --probe-ring same  --allow-oversub --dump @DUMP@
    cell $L mproxy T4_R32_B16_other latload 8 $bg 600 - '^mproxy_' "$E2" -- "$MPROXY" $MPA $(MPCFG T4_R32_B16) --mode latload $LI --bg-ctas $bg --probe-ring other --dump @DUMP@
    cell $L mproxy T8_R32_B16_other latload 8 $bg 600 - '^mproxy_' "$E2" -- "$MPROXY" $MPA $(MPCFG T8_R32_B16) --mode latload $LI --bg-ctas $bg --probe-ring other --dump @DUMP@
    # UCCL-EP T8: shared FIFO+worker / private FIFO+shared worker / private FIFO+private worker
    local pr
    for pr in same thread other; do
      POSTENV="UCCL_IB_HCA=$NIC" cell $L ucclep T8_C8_$pr latload 8 $bg 600 - '^ucclep_' "$E2" -- "$(UCCL 8)" --mode latload $LI --bg-ctas $bg --probe-ring $pr --dump @DUMP@
    done
    # MSCCL++ original, 4 services: shared service vs reserved service; FIFO sized to the producer bound (8192 >= 5632)
    for pr in same other; do
      POSTENV="MSCCLPP_DEBUG=WARN" cell $L mscclpp svc4_$pr latload 8 $bg 600 - '^mscclpp_' "$E2" -- "$MSC" --services 4 --fifo-size 8192 --mode latload $LI --bg-ctas $bg --probe-ring $pr --dump @DUMP@
    done
  done
  # fabric-lib: native bounded CPU background (512-page requests, 2 in flight) on both hosts, unpaced + two paced rates
  local FA="--hosts $HOSTS --bytes 8 --probe-iters 1000 --warmup 100 --bg-pages 512 --bg-outstanding 2"
  cell $L fabriclib bg512x2        latload 8 1 300 $FABF '^fabriclib_' "$E2" -- "$FAB" --mode latload $FA --dump @DUMP@
  cell $L fabriclib bg512x2_p100us latload 8 1 300 $FABF '^fabriclib_' "$E2" -- "$FAB" --mode latload $FA --bg-pace-us 100 --dump @DUMP@
  cell $L fabriclib bg512x2_p500us latload 8 1 300 $FABF '^fabriclib_' "$E2" -- "$FAB" --mode latload $FA --bg-pace-us 500 --dump @DUMP@
}

# ============================================================ R3: handoff ====
r3_rep() {
  local L=r3 I="--bytes 8 --iters 5000 --warmup 500" k nm
  for k in "shipped:" "tuned:$TUNED"; do nm=${k%%:*}; k=${k#*:}
    # enqueue -> GPU-observed consumption ack from a FIFO-only worker; 1 producer, then 4x256 producers on the shared ring
    cell $L mproxy ${nm}_fifo_p1     ack 8 0 300 - '^mproxy_' "$E2" -- "$MPROXY" $MPA $(MPCFG T1_R1_B1) $k --worker fifo-only --mode ack $I --dump @DUMP@
    cell $L mproxy ${nm}_fifo_p1024  ack 8 0 300 - '^mproxy_' "$E2" -- "$MPROXY" $MPA $(MPCFG T1_R1_B1) $k --worker fifo-only --mode ack --bytes 8 --iters 200 --warmup 20 --ctas 4 --cta-threads 256 --dump @DUMP@
    # same probe against the normal worker = put+completion reference
    cell $L mproxy ${nm}_normal_p1   ack 8 0 300 - '^mproxy_' "$E2" -- "$MPROXY" $MPA $(MPCFG T1_R1_B1) $k --mode ack $I --dump @DUMP@
    cell $L mproxy ${nm}_fifo_p1     issue 8 0 300 - '^mproxy_' "$E2" -- "$MPROXY" $MPA $(MPCFG T1_R1_B1) $k --worker fifo-only --mode issue $I
  done
}

# ============================================================ R4: capacity ===
r4_rep() {
  local L=r4 R="--bytes 8 --iters 1000 --warmup 100 --ctas 16 --cta-threads 256" c T S B nm C
  # mini-proxy R=32, T in {1,2,4,8}, B in {1,16}, 16 CTAs x 256
  for c in T1_R32_B1 T1_R32_B16 T2_R32_B1 T2_R32_B16 T4_R32_B1 T4_R32_B16 T8_R32_B1 T8_R32_B16; do
    cell $L mproxy $c msgrate 8 0 300 - '^mproxy_' "$E2" -- "$MPROXY" $MPA $(MPCFG $c) --mode msgrate $R
  done
  # UCCL-EP workers {1,2,4,8} x CTAs {4,16,64} (T1/C64 = 2048 producers per FIFO = exactly the bound)
  for T in 1 2 4 8; do for C in 4 16 64; do
    POSTENV="UCCL_IB_HCA=$NIC" cell $L ucclep T${T}_C8 msgrate 8 0 300 - '^ucclep_' "$E2" -- "$(UCCL $T)" --mode msgrate --bytes 8 --iters 1000 --warmup 100 --ctas $C --cta-threads 256
  done; done
  # MSCCL++ original + patched, services {1,2,4,8} x CTAs {4,16,64}; FIFO 16384 >= 64*256 producers
  for B in "$MSC:mscclpp" "$MSCT:mscclppt"; do nm=${B#*:}; B=${B%%:*}
    for S in 1 2 4 8; do for C in 4 16 64; do
      POSTENV="MSCCLPP_DEBUG=WARN" cell $L $nm svc$S msgrate 8 0 300 - '^mscclpp_' "$E2" -- "$B" --services $S --fifo-size 16384 --mode msgrate --bytes 8 --iters 1000 --warmup 100 --ctas $C --cta-threads 256
    done; done
  done
  # GIN Proxy workers {1,2,4} (NCCL_GIN_MAX_CONNECTIONS = 4), 16 CTAs x 256, 4 contexts
  for T in 1 2 4; do
    POSTENV="NCCL_GIN_TYPE=2 NCCL_GIN_PROXY_NTHREADS=$T $GINENV" cell $L ginproxy nthr${T}_ctx4 msgrate 8 0 300 - '^gin_' "$E2" -- "$GIN" --mode msgrate --bytes 8 --iters 1000 --warmup 100 --ctas 16 --threads 256 --contexts 4 --boost-ms 200
  done
  # GPU-submitted anchors at the same 16x256 shape
  POSTENV="$IBGDA_ENV" cell $L ibgda rc16 msgrate 8 0 300 $NVF "$NVRE" "$E2" -- "$NV" --mode msgrate --bytes 8 --iters 1000 --warmup 100 --ctas 16 --threads 256 --boost-ms 200
  POSTENV="NCCL_GIN_TYPE=3 $GINENV" cell $L gdaki dbagg_ctx16_t32 msgrate 8 0 300 - '^gin_' "$E2" -- "$GIN" --mode msgrate --bytes 8 --iters 1000 --warmup 100 --ctas 16 --threads 32 --contexts 16 --disc 2 --boost-ms 200
  cell $L minigda ${MTAG}_q16_b16 msgrate 8 0 300 - '^minigda' "$MGR" -- "$MGDA" --dev auto --mode msgrate --bytes 8 --inline off --posts 65536 --qps 16 --batch 16
  # fabric-lib: one worker, paged submission K pages/call (4 in flight) and the plain single-write loop (64 in flight)
  local FA="--hosts $HOSTS --bytes 8"
  cell $L fabriclib k64   msgrate 8 0 300 $FABF '^fabriclib_' "$E2" -- "$FAB" --mode msgrate $FA --pages 64   --iters 2000 --warmup 200 --outstanding 4
  cell $L fabriclib k512  msgrate 8 0 300 $FABF '^fabriclib_' "$E2" -- "$FAB" --mode msgrate $FA --pages 512  --iters 1000 --warmup 100 --outstanding 4
  cell $L fabriclib k4096 msgrate 8 0 300 $FABF '^fabriclib_' "$E2" -- "$FAB" --mode msgrate $FA --pages 4096 --iters 500  --warmup 50  --outstanding 4
  cell $L fabriclib w64   rate    8 0 300 $FABF '^fabriclib_' "$E2" -- "$FAB" --mode rate    $FA --window 64 --iters 100000 --warmup 1000
  # latency/throughput tradeoff: T1, R8, B in {1,16}, 64 CTAs, private probe ring; unpaced + matched-rate (4 ms/thread ~ 4 M msg/s)
  local LI="--bytes 8 --iters 1000 --warmup 100 --bg-ctas 64 --probe-ring other"
  cell $L mproxy T1_R8_B1_other   latload 8 64 600 - '^mproxy_' "$E2" -- "$MPROXY" $MPA $(MPCFG T1_R8_B1)  --mode latload $LI --dump @DUMP@
  cell $L mproxy T1_R8_B16_other  latload 8 64 600 - '^mproxy_' "$E2" -- "$MPROXY" $MPA $(MPCFG T1_R8_B16) --mode latload $LI --dump @DUMP@
  cell $L mproxy T1_R8_B1_other_p4ms  latload 8 64 600 - '^mproxy_' "$E2" -- "$MPROXY" $MPA $(MPCFG T1_R8_B1)  --mode latload $LI --bg-pace-ns 4000000 --dump @DUMP@
  cell $L mproxy T1_R8_B16_other_p4ms latload 8 64 600 - '^mproxy_' "$E2" -- "$MPROXY" $MPA $(MPCFG T1_R8_B16) --mode latload $LI --bg-pace-ns 4000000 --dump @DUMP@
}

# ============================================================ R5: payload ====
r5_rep() {
  local L=r5 BY C IT P W
  for BY in $BYTES; do
    C=$(ctas_for $BY); IT=$(riters_for $BY); W=$((IT / 10)); P=$(( BY <= 2048 ? 65536 : ( BY <= 32768 ? 16384 : 4096 ) ))
    # pipelined goodput (resources vary by size: CTAs 16/4/1, QPs/contexts follow; recorded in cfg)
    POSTENV="$IBGDA_ENV" cell $L ibgda rc16_c$C msgrate $BY 0 600 $NVF "$NVRE" "$E2" -- "$NV" --mode msgrate --bytes $BY --iters $IT --warmup $W --ctas $C --threads 256 --boost-ms 200
    POSTENV="NCCL_GIN_TYPE=3 $GINENV" cell $L gdaki dbagg_ctx${C}_t32 msgrate $BY 0 600 - '^gin_' "$E2" -- "$GIN" --mode msgrate --bytes $BY --iters $IT --warmup $W --ctas $C --threads 32 --contexts $C --disc 2 --boost-ms 200
    POSTENV="NCCL_GIN_TYPE=2 NCCL_GIN_PROXY_NTHREADS=4 $GINENV" cell $L ginproxy nthr4_ctx${C} msgrate $BY 0 600 - '^gin_' "$E2" -- "$GIN" --mode msgrate --bytes $BY --iters $IT --warmup $W --ctas $C --threads 256 --contexts $C --boost-ms 200
    cell $L minigda o5p2_q${C}_b16 msgrate $BY 0 600 - '^minigda' "$MGR" -- "$MGDA" --dev auto --mode msgrate --bytes $BY --inline off --posts $P --qps $C --batch 16
    cell $L mproxy T4_R32_B16 msgrate $BY 0 600 - '^mproxy_' "$E2" -- "$MPROXY" $MPA $(MPCFG T4_R32_B16) --mode msgrate --bytes $BY --iters $IT --warmup $W --ctas $C --cta-threads 256
    POSTENV="UCCL_IB_HCA=$NIC" cell $L ucclep T8_C8 msgrate $BY 0 600 - '^ucclep_' "$E2" -- "$(UCCL 8)" --mode msgrate --bytes $BY --iters $IT --warmup $W --ctas $C --cta-threads 256
    POSTENV="MSCCLPP_DEBUG=WARN" cell $L mscclpp  svc4 msgrate $BY 0 600 - '^mscclpp_' "$E2" -- "$MSC"  --services 4 --fifo-size 8192 --mode msgrate --bytes $BY --iters $IT --warmup $W --ctas $C --cta-threads 256
    POSTENV="MSCCLPP_DEBUG=WARN" cell $L mscclppt svc4 msgrate $BY 0 600 - '^mscclpp_' "$E2" -- "$MSCT" --services 4 --fifo-size 8192 --mode msgrate --bytes $BY --iters $IT --warmup $W --ctas $C --cta-threads 256
    cell $L fabriclib k512 msgrate $BY 0 600 Experiments/fabriclib_native/env.sh '^fabriclib_' "$E2" -- "$FAB" --hosts $HOSTS --mode msgrate --bytes $BY --pages 512 --iters $IT --warmup $W --outstanding 4
    # single-operation put+completion at the same size
    POSTENV="$IBGDA_ENV" cell $L ibgda rc16 put_lat $BY 0 300 $NVF "$NVRE" "$E2" -- "$NV" --mode put_lat --bytes $BY --iters 2000 --warmup 200 --boost-ms 200
    POSTENV="NCCL_GIN_TYPE=3 $GINENV" cell $L gdaki ctx1 putc $BY 0 300 - '^gin_' "$E2" -- "$GIN" --mode putc --bytes $BY --iters 2000 --warmup 500 --contexts 1 --boost-ms 200
    POSTENV="NCCL_GIN_TYPE=2 NCCL_GIN_PROXY_NTHREADS=4 $GINENV" cell $L ginproxy nthr4_ctx1 putc $BY 0 300 - '^gin_' "$E2" -- "$GIN" --mode putc --bytes $BY --iters 2000 --warmup 500 --contexts 1 --boost-ms 200
    cell $L minigda o5p2_ptr lat $BY 0 300 - '^minigda' "$MG" -- "$MGDA" --dev auto --mode lat --bytes $BY --inline off --iters 2000 --warmup 200
    cell $L mproxy T4_R32_B16 putc $BY 0 300 - '^mproxy_' "$E2" -- "$MPROXY" $MPA $(MPCFG T4_R32_B16) --mode putc --bytes $BY --iters 2000 --warmup 200
    POSTENV="UCCL_IB_HCA=$NIC" cell $L ucclep T8_C8 putc $BY 0 300 - '^ucclep_' "$E2" -- "$(UCCL 8)" --mode putc --bytes $BY --iters 2000 --warmup 200
    POSTENV="MSCCLPP_DEBUG=WARN" cell $L mscclpp  svc4 putc $BY 0 300 - '^mscclpp_' "$E2" -- "$MSC"  --services 4 --fifo-size 8192 --mode putc --bytes $BY --iters 2000 --warmup 200
    POSTENV="MSCCLPP_DEBUG=WARN" cell $L mscclppt svc4 putc $BY 0 300 - '^mscclpp_' "$E2" -- "$MSCT" --services 4 --fifo-size 8192 --mode putc --bytes $BY --iters 2000 --warmup 200
    cell $L fabriclib dom1 putc $BY 0 300 Experiments/fabriclib_native/env.sh '^fabriclib_' "$E2" -- "$FAB" --hosts $HOSTS --mode putc --bytes $BY --iters 2000 --warmup 200
  done
}

# ------------------------------------------------------------- provenance ---
{
  echo "stamp=$STAMP pair=$PAIR jobid=$JOBID reps=$REPS legs=$LEGS nic=$NIC bin=$BIN"
  echo "git: $(git -C "$HERE" rev-parse --short HEAD 2>/dev/null) $(git -C "$HERE" rev-parse --abbrev-ref HEAD 2>/dev/null) dirty=$(git -C "$HERE" status --porcelain 2>/dev/null | wc -l)"
  echo "nvcc: $(nvcc --version | tail -1)"
  echo "nvshmem: 3.7.2 ($NVF); nccl: 2.31.2 (~/Code/nccl-2.31.2); uccl: $(git -C ~/Code/uccl rev-parse --short HEAD 2>/dev/null); mscclpp: $(git -C ~/Code/mscclpp rev-parse --short HEAD 2>/dev/null) (+ const-ref patch in ~/Code/mscclpp-tuned); fabric-lib: pplx-garden $(git -C ~/Code/pplx-garden rev-parse --short HEAD 2>/dev/null)"
  echo "-- binaries"; (cd "$BIN" && md5sum $(ls | grep -v MD5SUMS))
} > "$OUT/versions${PROV_SFX:-}.txt" 2>&1
env | sort > "$OUT/env${PROV_SFX:-}.txt"
for h in $N1 $N2; do
  srun ${JOBID:+--jobid=$JOBID} -w "$h" -N1 -n1 --overlap --export=ALL bash -c '
    echo "== $(hostname) $(date -u +%FT%TZ)"; cat /proc/driver/nvidia/version | head -1
    nvidia-smi --query-gpu=index,pci.bus_id,clocks.sm,clocks.max.sm --format=csv,noheader
    nvidia-smi --query-compute-apps=pid,process_name,used_memory --format=csv,noheader
    nvidia-smi topo -m 2>/dev/null | head -12
    lscpu | grep -E "Model name|NUMA node"; taskset -cp $$
    for d in /sys/class/infiniband/mlx5_*; do n=$(basename $d); p=$(readlink -f $d/device)
      echo "$n ${p##*/} numa=$(cat $p/numa_node) lid=$(cat $d/ports/1/lid) rate=$(cat $d/ports/1/rate) fw=$(cat $d/fw_ver)"; done' \
    </dev/null > "$OUT/topo_$h${PROV_SFX:-}.txt" 2>&1
done

echo "== sec43 pair=$PAIR reps=$REPS legs=$LEGS -> $OUT" >&2
for REP in $(seq 1 "$REPS"); do
  echo "===== REP $REP/$REPS $(date -u +%H:%M:%S) =====" >&2
  for leg in $LEGS; do ${leg}_rep; done
done
echo "===== sec43 done $(date -u +%H:%M:%S) -> $OUT" >&2
echo "-- cells: $(($(wc -l < "$CELLS") - 1)) total, $(awk -F, 'NR>1 && $11==0' "$CELLS" | wc -l) invalid/empty" >&2
awk -F, 'NR>1 && $11==0 {print "   INVALID c"$1" r"$2" "$3"/"$4"/"$5"/"$6" b="$7" bg="$8" rc="$9" rows="$10" "$14}' "$CELLS" >&2
