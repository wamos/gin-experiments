#!/usr/bin/env bash
# cpu_sampler.sh <regex> [interval_s] -- long-lived per-node CPU telemetry for proxy/bench threads.
# Kolyoz nodes expose no cpufreq sysfs and perf_event_paranoid=2, so the effective frequency of a
# busy-polling proxy worker is measured as user cycles per task-clock of the thread (perf --per-thread
# on our own pids). Every interval, each matching process of the current user is sampled for 1 s.
# Output lines: "PERF <epoch> host=<h> pid=<p> comm=<c>" followed by perf's CSV rows
# (<comm>-<tid>,<count>,<unit>,<event>,...). GHz of a thread = cycles:u / task-clock(ms).
# Run pinned to far-socket cores (56-63) so the sampler does not share the workers' cores.
pat=${1:?regex}; iv=${2:-5}
me=$(id -u)
while :; do
  for p in $(pgrep -u "$me" -f "$pat"); do
    c=$(cat /proc/$p/comm 2>/dev/null) || continue
    case "$c" in bash|srun|perf|sleep|timeout|pgrep|slurmstepd|cpu_sampler.sh) continue ;; esac
    echo "PERF $(date -u +%s.%N) host=$(hostname -s) pid=$p comm=$c"
    perf stat --per-thread -x, -e cycles:u,instructions:u,task-clock -p "$p" -- sleep 1 2>&1 \
      | grep -E 'cycles|instructions|task-clock' | awk -F, '$2+0 > 0'
  done
  sleep "$iv"
done
