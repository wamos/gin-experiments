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
HERE=${SEC43_HERE:-$(cd "$(dirname "$0")/../../.." && pwd)}  # repo root: sources env/, writes results/
JOBID=${JOBID:-${SLURM_JOB_ID:-}}
PAIR=${PAIR:-kolyoz41,kolyoz59}
REPS=${REPS:-3}
LEGS=${LEGS:-h3}
BIN=${BIN:-$HOME/h3bin}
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
GIN=${GIN:-$BIN/gin_bench_231s_h3}
NV=$BIN/ibgda_bench_372s
MPROXY=${MPROXY:-$BIN/mproxy_bench_h3}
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
  # DRY=1: write the planned cell to $OUT/plan.csv and run nothing (machine-readable run plan)
  if [[ -n "${DRY:-}" ]]; then CELL=$((CELL + 1)); echo "$CELL,$REP,$leg,$stack,$cfg,$mode,$by,$bg,$to,\"${POSTENV:-}\",\"$*\"" >> "$OUT/plan.csv"; return 0; fi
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

# ============================================================ H3 (2026-09-15) =
# H3, loaded-latency ownership controls, on the Figure-1 pair (kolyoz41 initiator <-> kolyoz59), binaries ~/h3bin
# (b4c2462b + bench_boost.cuh, inert without BENCH_BOOST_MS, + H3 fixed-pool flags; patch ~/h3bin/h3.patch).
# Treatment order alternates with REP. Background load runs on both endpoints (both benches load both ranks).
H3G="NCCL_GIN_TYPE=3 $GINENV"
H3LI="--bytes 8 --iters 1000 --warmup 100"
h3_rep() {
  local L=h3 bg idx pr
  # (3) GDAKI matched ownership: 65 contexts allocated in both treatments, background pool = contexts 0..63 with
  # GPU-wide sharing in both, probe with GPU scope on reserved ctx 64 vs on background ctx 0 (used by bg CTA 0).
  for bg in ${H3_BGS_OWN:-0 16 64}; do
    local ord=(64 0); (( REP % 2 == 0 )) && ord=(0 64)
    for idx in "${ord[@]}"; do
      POSTENV="$H3G" cell $L gdaki ctx65_pool64_gpu_probe$idx latload 8 $bg 600 - '^gin_' "$E2" -- "$GIN" --mode latload $H3LI --boost-ms 200 --bg-ctas $bg --bg-threads 8 --contexts 65 --disc 2 --bg-ctx-pool 64 --probe-ctx-idx $idx --bg-scope gpu --probe-scope gpu --dump @DUMP@
    done
    # historical private-context reference (probe ctx 64, CTA-scope background on 0..63), same binary
    POSTENV="$H3G" cell $L gdaki ctx65_t8_other latload 8 $bg 600 - '^gin_' "$E2" -- "$GIN" --mode latload $H3LI --boost-ms 200 --bg-ctas $bg --bg-threads 8 --contexts 65 --disc 2 --probe-ctx other --dump @DUMP@
  done
  # (2) GDAKI historical one shared context (GPU scope), every rep (run_sec43.sh ran it in rep 1 only)
  for bg in ${H3_BGS_SHARED:-1 4 16 64}; do
    POSTENV="$H3G" cell $L gdaki ctx1_t8_same_gpuscope latload 8 $bg 300 - '^gin_' "$E2" -- "$GIN" --mode latload $H3LI --boost-ms 200 --bg-ctas $bg --bg-threads 8 --contexts 1 --disc 2 --probe-ctx same --probe-scope gpu --dump @DUMP@
  done
  # (1) mini-proxy shared vs reserved probe ring at fixed T4/R32/B16 and a fixed background pool of rings 0..30:
  # same = probe on ring 0 (shared with background CTAs 0, 31, 62; atomic producers), other = probe on ring 31.
  # Worker t owns rings t, t+4, ...: ring 31 belongs to worker 3, which also serves background rings, so the
  # reserved ring does not reserve a worker. BGREADY wait raised to 120 s (flagged; t_ready_ms is logged).
  for bg in ${H3_BGS_RING:-0 1 4 16 64}; do
    local ordr=(same other); (( REP % 2 == 0 )) && ordr=(other same)
    for pr in "${ordr[@]}"; do
      cell $L mproxy T4_R32_B16_bg31_$pr latload 8 $bg 600 - '^mproxy_' "$E2" -- "$MPROXY" $MPA $(MPCFG T4_R32_B16) --mode latload $H3LI --bg-ctas $bg --probe-ring $pr --bg-rings 31 --bg-ready-ms 120000 --dump @DUMP@
    done
  done
}
# (4a) pacing pilot at 64 background CTAs (one pass): maps --bg-pace-ns to achieved carried rate for both stacks.
h3pilot_rep() {
  local L=h3pilot p
  for p in ${H3_PILOT_PACES:-1000 10000 100000 1000000}; do
    POSTENV="$H3G" cell $L gdaki ctx65_pool64_gpu_probe64_p$p latload 8 64 600 - '^gin_' "$E2" -- "$GIN" --mode latload $H3LI --boost-ms 200 --bg-ctas 64 --bg-threads 8 --contexts 65 --disc 2 --bg-ctx-pool 64 --probe-ctx-idx 64 --bg-scope gpu --probe-scope gpu --bg-pace-ns $p --dump @DUMP@
    cell $L mproxy T4_R32_B16_bg31_other_p$p latload 8 64 600 - '^mproxy_' "$E2" -- "$MPROXY" $MPA $(MPCFG T4_R32_B16) --mode latload $H3LI --bg-ctas 64 --probe-ring other --bg-rings 31 --bg-ready-ms 120000 --bg-pace-ns $p --dump @DUMP@
  done
}
# (4b) paced comparison: H3_PACE_GDAKI / H3_PACE_MPROXY are index-matched pace lists chosen from the pilot so the
# achieved rates of the two stacks match within the declared tolerance; level 1 also runs the shared treatments.
h3pace_rep() {
  local L=h3pace i
  local -a PG=(${H3_PACE_GDAKI:?}) PM=(${H3_PACE_MPROXY:?})
  for i in "${!PG[@]}"; do
    POSTENV="$H3G" cell $L gdaki ctx65_pool64_gpu_probe64_lvl$((i+1))_p${PG[i]} latload 8 64 600 - '^gin_' "$E2" -- "$GIN" --mode latload $H3LI --boost-ms 200 --bg-ctas 64 --bg-threads 8 --contexts 65 --disc 2 --bg-ctx-pool 64 --probe-ctx-idx 64 --bg-scope gpu --probe-scope gpu --bg-pace-ns ${PG[i]} --dump @DUMP@
    cell $L mproxy T4_R32_B16_bg31_other_lvl$((i+1))_p${PM[i]} latload 8 64 600 - '^mproxy_' "$E2" -- "$MPROXY" $MPA $(MPCFG T4_R32_B16) --mode latload $H3LI --bg-ctas 64 --probe-ring other --bg-rings 31 --bg-ready-ms 120000 --bg-pace-ns ${PM[i]} --dump @DUMP@
    if (( i == 0 )); then
      POSTENV="$H3G" cell $L gdaki ctx65_pool64_gpu_probe0_lvl1_p${PG[i]} latload 8 64 600 - '^gin_' "$E2" -- "$GIN" --mode latload $H3LI --boost-ms 200 --bg-ctas 64 --bg-threads 8 --contexts 65 --disc 2 --bg-ctx-pool 64 --probe-ctx-idx 0 --bg-scope gpu --probe-scope gpu --bg-pace-ns ${PG[i]} --dump @DUMP@
      cell $L mproxy T4_R32_B16_bg31_same_lvl1_p${PM[i]} latload 8 64 600 - '^mproxy_' "$E2" -- "$MPROXY" $MPA $(MPCFG T4_R32_B16) --mode latload $H3LI --bg-ctas 64 --probe-ring same --bg-rings 31 --bg-ready-ms 120000 --bg-pace-ns ${PM[i]} --dump @DUMP@
    fi
  done
}
# (5) delayed responder at a representative loaded point: the RTT must move by the hold (50 us).
h3delay_rep() {
  local L=h3delay
  POSTENV="$H3G" cell $L gdaki ctx65_pool64_gpu_probe64_d50u latload 8 16 600 - '^gin_' "$E2" -- "$GIN" --mode latload $H3LI --boost-ms 200 --bg-ctas 16 --bg-threads 8 --contexts 65 --disc 2 --bg-ctx-pool 64 --probe-ctx-idx 64 --bg-scope gpu --probe-scope gpu --resp-delay-ns 50000 --dump @DUMP@
  cell $L mproxy T4_R32_B16_bg31_other_d50u latload 8 16 600 - '^mproxy_' "$E2" -- "$MPROXY" $MPA $(MPCFG T4_R32_B16) --mode latload $H3LI --bg-ctas 16 --probe-ring other --bg-rings 31 --bg-ready-ms 120000 --resp-delay-ns 50000 --dump @DUMP@
}
# CPU telemetry (proxy worker effective frequency) on both endpoints for the whole run.
if [[ -z "${NO_SAMPLER:-}" && -z "${DRY:-}" ]]; then
  for h in $N1 $N2; do
    srun ${JOBID:+--jobid=$JOBID} -w "$h" -N1 -n1 --overlap --export=ALL taskset -c 56-63 bash "$HERE/scripts/validation/pibB/cpu_sampler.sh" 'gin_bench|mproxy_bench' "${SAMPLE_S:-15}" \
      </dev/null >> "$OUT/cpu_telemetry_$h.txt" 2>&1 &
    SAMPLER_PIDS="${SAMPLER_PIDS:-} $!"
  done
  trap 'kill $SAMPLER_PIDS 2>/dev/null' EXIT
fi

# ------------------------------------------------------------- provenance ---
{
  echo "stamp=$STAMP pair=$PAIR jobid=$JOBID reps=$REPS legs=$LEGS nic=$NIC bin=$BIN"
  echo "git: $(git -C "$HERE" rev-parse --short HEAD 2>/dev/null) $(git -C "$HERE" rev-parse --abbrev-ref HEAD 2>/dev/null) dirty=$(git -C "$HERE" status --porcelain 2>/dev/null | wc -l)"
  echo "nvcc: $(nvcc --version | tail -1)"
  echo "nvshmem: 3.7.2 ($NVF); nccl: 2.31.2 (~/Code/nccl-2.31.2); uccl: $(git -C ~/Code/uccl rev-parse --short HEAD 2>/dev/null); mscclpp: $(git -C ~/Code/mscclpp rev-parse --short HEAD 2>/dev/null) (+ const-ref patch in ~/Code/mscclpp-tuned); fabric-lib: pplx-garden $(git -C ~/Code/pplx-garden rev-parse --short HEAD 2>/dev/null)"
  echo "-- binaries"; (cd "$BIN" && md5sum $(ls | grep -v -E "MD5SUMS|patch$")); echo "-- runner"; md5sum "$0" "$HERE/scripts/validation/pibB/cpu_sampler.sh"
} > "$OUT/versions${PROV_SFX:-}.txt" 2>&1
env | sort > "$OUT/env${PROV_SFX:-}.txt"
for h in $( [[ -z "${DRY:-}" ]] && echo $N1 $N2 ); do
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

echo "== h3 pair=$PAIR reps=$REPS legs=$LEGS -> $OUT" >&2
for REP in $(seq 1 "$REPS"); do
  echo "===== REP $REP/$REPS $(date -u +%H:%M:%S) =====" >&2
  for leg in $LEGS; do ${leg}_rep; done
done
echo "===== h3 done $(date -u +%H:%M:%S) -> $OUT" >&2
echo "-- cells: $(($(wc -l < "$CELLS") - 1)) total, $(awk -F, 'NR>1 && $11==0' "$CELLS" | wc -l) invalid/empty" >&2
awk -F, 'NR>1 && $11==0 {print "   INVALID c"$1" r"$2" "$3"/"$4"/"$5"/"$6" b="$7" bg="$8" rc="$9" rows="$10" "$14}' "$CELLS" >&2
