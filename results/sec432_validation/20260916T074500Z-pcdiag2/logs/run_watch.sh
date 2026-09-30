#!/usr/bin/env bash
# Run one pc cell; if the CSV is still empty after STALL_S, capture host stacks +
# GPU state on both ranks (pgrep bracket trick), then kill. Keeps everything.
set -uo pipefail
E=/home/user/Code/Dissecting-IBGDA/Dissecting-IBGDA-Experiments
S=$E/results/sec432_validation/20260916T074500Z-pcdiag2
JOBID=1561452; BIN=${BIN:-seam2_372r_lean_O3}; TAG=${TAG:?}; TMO=${TMO:-900}; STALL_S=${STALL_S:-150}
export SLURM_HOSTFILE=$S/hostfile
source $E/env/nvshmem372_env.sh
export NVSHMEM_IBGDA_NUM_RC_PER_PE=${RC:-16}
SRUN="srun --jobid=$JOBID --mpi=pmix -m arbitrary -N2 -n2 --ntasks-per-node=1 --gpus-per-task=1 --overlap --export=ALL"
echo "### $(date -u +%FT%TZ) TAG=$TAG BIN=$BIN RC=$NVSHMEM_IBGDA_NUM_RC_PER_PE STALL_S=$STALL_S args='$*'" | tee -a $S/logs/pcdiag2.log
timeout $TMO $SRUN stdbuf -oL -eL $E/Experiments/sec432/bin/$BIN --mode seam "$@" \
  > $S/raw/$TAG.csv 2> $S/raw/$TAG.err </dev/null &
PID=$!
t=0; captured=0
while kill -0 $PID 2>/dev/null; do
  if (( t >= STALL_S )) && [[ ! -s $S/raw/$TAG.csv ]] && (( captured == 0 )); then
    captured=1
    { echo "##### STALL CAPTURE $TAG after ${t}s $(date -u +%FT%TZ)"
      for node in kolyoz59 kolyoz58; do
        echo "########## $node"
        srun --jobid=$JOBID -w $node -N1 -n1 --overlap --export=ALL bash -c '
          P=$(pgrep -u $USER -f "seam2_37[2]r_lean_O3" | head -1)
          echo "host=$(hostname) pid=$P"
          if [ -n "$P" ]; then
            grep -E "^State|^Threads" /proc/$P/status
            echo "--- wchan ---"; for x in /proc/$P/task/*; do echo "$(basename $x) $(cat $x/comm) $(cat $x/wchan 2>/dev/null)"; done
            echo "--- gstack ---"; timeout 90 gstack $P 2>&1 | head -60
          fi
          echo "--- compute-apps ---"; nvidia-smi --query-compute-apps=pid,used_memory --format=csv,noheader
          echo "--- gpu ---"; nvidia-smi --query-gpu=index,utilization.gpu,clocks.sm,power.draw --format=csv,noheader' </dev/null 2>&1
      done; } >> $S/logs/stacks_$TAG.txt
    echo "### captured stacks -> logs/stacks_$TAG.txt; killing" | tee -a $S/logs/pcdiag2.log
    kill $PID 2>/dev/null; sleep 5; pkill -P $PID 2>/dev/null
    break
  fi
  sleep 5; t=$((t+5))
done
wait $PID; rc=$?
echo "### rc=$rc rows=$(grep -c '^pc,nvshmem' $S/raw/$TAG.csv 2>/dev/null) t=${t}s captured=$captured" | tee -a $S/logs/pcdiag2.log
