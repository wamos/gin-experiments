#!/usr/bin/env bash
# sec432-validation campaign driver: the v2 seam binaries on one pinned
# node pair, passes outer, legs rotated per pass (identity / reversed / rotated),
# state and event order rotated inside each process by --seam-pass.
#
#   JOBID=<id> OUT=<stamp dir> [INIT=kolyoz59 TGT=kolyoz58] [PASSES="1 2 3"] \
#   [LEGS="mgda_inst_O3 ..."] [TAG=core] [SUFFIX=rc64] [SEAM="..."] [SMOKE=1] ./run_sec432.sh
#
# leg name = <impl>_<flavor>_<opt> -> sec432/bin/seam2_<leg>; impl decides the
# launcher and env. Proxy legs add the active_sig64 state; *_O2 legs run only
# the 16-transfer cells (the 09-13 flags control). Every run starts with the
# generated-code gate (check_seam_codegen.py) on the exact binaries; a FAIL
# stops the campaign before any timing.
#
# Stall watchdog: srun steps on this pair occasionally hang in PMIx wire-up
# (both ranks alive, no CUDA context, no output). If a leg's CSV is still empty
# after STALL_S seconds the step is killed, its files are kept as
# <base>.stall<k>.{csv,err}, and the leg is retried (RETRIES times).
set -uo pipefail
HERE="${SEC432_HERE:-$(cd "$(dirname "$0")" && pwd)}"
E="$(cd "$HERE/.." && pwd)"
ROOT="$(cd "$E/.." && pwd)"
JOBID=${JOBID:?}
OUT=${OUT:?}
INIT=${INIT:-kolyoz59}
TGT=${TGT:-kolyoz58}
PASSES=${PASSES:-"1 2 3"}
TAG=${TAG:-core}
SUFFIX=${SUFFIX:-}            # appended to raw file names after the leg (e.g. rc64); no underscores
LEGS=${LEGS:-"mgda_inst_O3 mgda_lean_O3 mproxy_inst_O3 mproxy_lean_O3 372r_inst_O3 372r_lean_O3 372i_inst_O3 372i_lean_O3 gin231_inst_O3 gin231_lean_O3 mgda_inst_O2 mproxy_inst_O2"}
RC_PER_PE=${RC_PER_PE:-16}
GIN_NCTX=${GIN_NCTX:-32}
LEG_TIMEOUT=${LEG_TIMEOUT:-2400}
STALL_S=${STALL_S:-150}
RETRIES=${RETRIES:-2}
if [[ -n "${SMOKE:-}" ]]; then
  SEAM=${SEAM:-"--seam-grid 528 --seam-tpb 256 --seam-iters 3 --seam-warm-min 5 --seam-warm-max 10 --seam-rounds 60000 --seam-callers c8 --seam-bytes 8 --seam-nev 0,4 --seam-states absent,dormant,empty,active,wait --seam-splits 2"}
else
  SEAM=${SEAM:-"--seam-grid 528 --seam-tpb 256 --seam-iters 15 --seam-rounds 60000 --seam-callers c8,s16 --seam-bytes 8 --seam-nev 0,4,16 --seam-states absent,dormant,empty,active,wait --seam-splits 2,4"}
fi
O2_NEV=${O2_NEV:-"--seam-nev 16"}
PROXY_FLAGS=${PROXY_FLAGS:-"--threads 4 --rings 32 --chain 16 --cpu-base 8 --push plain --inline off --consumed-cache on --producer atomic --compl gpu --sig-every 64"}
mkdir -p "$OUT/raw" "$OUT/logs" "$OUT/static"
RAW="$OUT/logs/run_${TAG}.log"
printf '%s\n%s\n' "$INIT" "$TGT" > "$OUT/hostfile"; export SLURM_HOSTFILE="$OUT/hostfile"
SRUN="srun --jobid=$JOBID --mpi=pmix -m arbitrary -N2 -n2 --ntasks-per-node=1 --gpus-per-task=1 --overlap --export=ALL"

{
  echo "### run_sec432 $(date -u +%FT%TZ) TAG=$TAG SUFFIX=$SUFFIX JOBID=$JOBID INIT=$INIT TGT=$TGT PASSES='$PASSES' STALL_S=$STALL_S RETRIES=$RETRIES"
  echo "### LEGS='$LEGS'"
  echo "### SEAM='$SEAM' O2_NEV='$O2_NEV'"
  echo "### PROXY_FLAGS='$PROXY_FLAGS' RC_PER_PE=$RC_PER_PE GIN_NCTX=$GIN_NCTX"
  for l in $LEGS; do echo "### bin $(md5sum $HERE/bin/seam2_$l | cut -c1-32) $(stat -c %y $HERE/bin/seam2_$l | cut -c1-19) seam2_$l"; done
  echo "### src $(cd $E && md5sum sec432/seamv2.cuh mgda_host.cpp mgda_device.cuh mini_proxy/mproxy_host.cpp mini_proxy/mproxy_device.cuh regcost_bench.cu | awk '{print $1" "$2}' | tr '\n' ';')"
  echo "### git $(git -C $ROOT rev-parse --short HEAD) dirty=$(git -C $ROOT status --short | wc -l)"
} >> "$RAW"

# generated-code gate on the exact binaries of this run
expect_for() {
  local l=$1 impl flavor opt; IFS=_ read -r impl flavor opt <<< "$l"
  local e="k_seam2=8.0,16.1,16.0;flavor=$flavor"
  [[ $impl == mgda || $impl == 372r ]] && e="$e;k_pc=8"
  echo "$e"
}
GATE_ARGS=()
for l in $LEGS; do GATE_ARGS+=(--bin "$HERE/bin/seam2_$l:$(expect_for $l)"); done
python3 "$HERE/check_seam_codegen.py" --out "$OUT/static/gate_${TAG}" "${GATE_ARGS[@]}" >> "$RAW" 2>&1 \
  || { echo "### CODEGEN GATE FAIL" >> "$RAW"; echo "codegen gate FAIL, see $OUT/static/gate_${TAG}/codegen_gate.csv" >&2; exit 1; }

snap() {
  local label=$1
  for node in $INIT $TGT; do
    timeout 120 srun --jobid=$JOBID -w "$node" -N1 -n1 --overlap --export=ALL bash -c '
      L='"$label"'; H=$(hostname)
      for d in /sys/class/infiniband/mlx5_*; do
        echo "$L,$H,nic,$(basename $d),$(cat $d/ports/1/counters/port_xmit_packets),$(cat $d/ports/1/counters/port_rcv_packets),$(cat $d/ports/1/counters/port_xmit_data),$(cat $d/ports/1/counters/port_rcv_data)"; done
      nvidia-smi --query-compute-apps=pid,process_name,used_memory --format=csv,noheader | sed "s/^/$L,$H,apps,/"
      nvidia-smi --query-gpu=index,clocks.sm,utilization.gpu,temperature.gpu,power.draw --format=csv,noheader | sed "s/^/$L,$H,gpu,/"
      echo "$L,$H,load,$(cut -d" " -f1-3 /proc/loadavg)"
      ps -eo pcpu,user,comm --sort=-pcpu | sed -n 2,6p | awk -v L=$L -v H=$H "{print L\",\"H\",top,\"\$1\",\"\$2\",\"\$3}"' </dev/null 2>>"$RAW"
  done >> "$OUT/logs/snapshots_${TAG}.csv"
}

order_for_pass() {  # pass -> rotated leg list
  local p=$1; local -a a=($LEGS); local n=${#a[@]} m=$(( (p - 1) % 3 ))
  if (( m == 1 )); then for ((i = n - 1; i >= 0; --i)); do printf '%s ' "${a[i]}"; done
  elif (( m == 2 )); then for ((i = 0; i < n; ++i)); do printf '%s ' "${a[(i + n / 2) % n]}"; done
  else printf '%s ' "${a[@]}"; fi
}

launch() {  # launch <impl> <binary> <args> <csv> <err>: runs the step in the background, sets LAUNCH_PID (no subshell, so wait works)
  local impl=$1 B=$2 S=$3 csv=$4 err=$5
  case $impl in
    mgda)   timeout $LEG_TIMEOUT $SRUN $B --mode seam --dev auto $S > "$csv" 2> "$err" & ;;
    mproxy) timeout $LEG_TIMEOUT $SRUN $B --mode seam --dev mlx5_0 $PROXY_FLAGS $S > "$csv" 2> "$err" & ;;
    372r)   ( source "$ROOT/env/nvshmem372_env.sh"; export NVSHMEM_IBGDA_NUM_RC_PER_PE=$RC_PER_PE
              exec timeout $LEG_TIMEOUT $SRUN $B --mode seam $S > "$csv" 2> "$err" ) & ;;
    372i)   ( source "$ROOT/env/nvshmem372i_env.sh"; export NVSHMEM_IBGDA_NUM_RC_PER_PE=$RC_PER_PE
              exec timeout $LEG_TIMEOUT $SRUN $B --mode seam $S > "$csv" 2> "$err" ) & ;;
    gin231) ( source "$ROOT/env/nccl231_gin_env.sh"
              exec timeout $LEG_TIMEOUT $SRUN $B --mode seam --seam-gin-nctx $GIN_NCTX $S > "$csv" 2> "$err" ) & ;;
  esac
  LAUNCH_PID=$!
}

leg() {  # leg <name> <pass>
  local l=$1 p=$2 impl flavor opt; IFS=_ read -r impl flavor opt <<< "$l"
  local base="$OUT/raw/${TAG}_${l}${SUFFIX:+_$SUFFIX}_p${p}"; local csv="$base.csv" err="$base.err"
  local B=$HERE/bin/seam2_$l
  local S="$SEAM --seam-pass $p"
  [[ $opt == O2 ]] && S="$S $O2_NEV"
  [[ $impl == mproxy ]] && S=$(echo "$S" | sed -E 's/(--seam-states [^ ]+)/\1,active_sig64/')
  echo "-- $(date -u +%T) $l${SUFFIX:+ $SUFFIX} pass=$p" >&2
  echo "### $(date -u +%T) leg=$l suffix=$SUFFIX pass=$p RC_PER_PE=$RC_PER_PE GIN_NCTX=$GIN_NCTX args='$S'" >> "$RAW"
  snap "pre_${TAG}_${l}${SUFFIX:+_$SUFFIX}_p${p}"
  local attempt=0 rc=0
  while :; do
    launch "$impl" "$B" "$S" "$csv" "$err"; local pid=$LAUNCH_PID
    local t=0 stalled=0
    while kill -0 $pid 2>/dev/null; do
      if (( t >= STALL_S )) && [[ ! -s "$csv" ]]; then stalled=1; break; fi
      sleep 5; t=$((t + 5))
    done
    if (( stalled )); then
      attempt=$((attempt + 1))
      echo "### STALL leg=$l pass=$p attempt=$attempt after ${t}s (empty csv); killing step" >> "$RAW"
      kill $pid 2>/dev/null; pkill -P $pid 2>/dev/null; wait $pid 2>/dev/null
      sleep 10
      mv "$csv" "$base.stall$attempt.csv"; mv "$err" "$base.stall$attempt.err"
      (( attempt > RETRIES )) && { echo "### GAVE UP leg=$l pass=$p" >> "$RAW"; rc=124; break; }
      continue
    fi
    wait $pid; rc=$?
    break
  done
  snap "post_${TAG}_${l}${SUFFIX:+_$SUFFIX}_p${p}"
  local rows=$(grep -cE '^(seam2,[^i]|pc,[^i])' "$csv" 2>/dev/null || true)
  echo "   rc=$rc rows=$rows" >&2
  echo "### rc=$rc rows=$rows attempts=$((attempt + 1))" >> "$RAW"
  grep -hE 'AFFINITY|SEAMWORKER|VALIDATE|ginType|\[mgda\] host=|error|FAIL|Abort|CUDA' "$err" 2>/dev/null | head -20 >> "$RAW"
}

for p in $PASSES; do
  for l in $(order_for_pass $p); do leg "$l" "$p"; done
done
echo "### done $(date -u +%FT%TZ)" >> "$RAW"
echo "done -> $OUT ($TAG${SUFFIX:+ $SUFFIX})" >&2
