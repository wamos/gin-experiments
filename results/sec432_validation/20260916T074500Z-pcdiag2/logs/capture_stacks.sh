#!/usr/bin/env bash
# Wait for the hung pc step, then capture host stacks + GPU state on both ranks.
set -uo pipefail
E=/home/user/Code/Dissecting-IBGDA/Dissecting-IBGDA-Experiments
S=$E/results/sec432_validation/20260916T074500Z-pcdiag2
JOBID=1561452; BIN=${BIN:-seam2_372r_lean_O3}; TAG=${TAG:-t2_stack}
sleep ${WAIT_S:-45}
for node in kolyoz59 kolyoz58; do
  echo "########## $node $(date -u +%T)"
  srun --jobid=$JOBID -w $node -N1 -n1 --overlap --export=ALL bash -c '
    B='"$BIN"'
    P=$(pgrep -u $USER -f "'"$BIN"'" | head -1)
    echo "pid=$P host=$(hostname)"
    [ -z "$P" ] && exit 0
    echo "--- /proc/$P/status ---"; grep -E "State|Threads" /proc/$P/status
    echo "--- wchan ---"; for t in /proc/$P/task/*; do echo "$(basename $t) $(cat $t/comm) $(cat $t/wchan 2>/dev/null)"; done
    echo "--- gstack ---"; timeout 60 gstack $P 2>&1 | head -80
    echo "--- compute-apps ---"; nvidia-smi --query-compute-apps=pid,used_memory --format=csv,noheader
    echo "--- gpu ---"; nvidia-smi --query-gpu=utilization.gpu,clocks.sm,power.draw --format=csv,noheader' </dev/null 2>&1
done
