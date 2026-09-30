#!/usr/bin/env bash
# The whole campaign, stage by stage, unattended.
#   JOBID=<id> OUT=<stamp dir> [STAGES="core kib7 pc queues"] [PASSES="1 2 3"] ./run_campaign_sec432.sh
# Every stage runs a frozen copy of run_sec432.sh (logs/run_sec432.<stage>.sh),
# so editing the runner during a campaign cannot change a running stage.
#   core    8 B, compute nlive 8 + streaming nlive 16, nev 0/4/16, absent/dormant/
#           empty/active/wait (+active_sig64 for the proxy), absent split 2/4
#           (occupancy control), all ten O3 legs in both flavors + the two O2 controls
#   kib7    7 KiB, same callers and nev, dormant/empty/active/wait, ten O3 legs
#   pc      producer/consumer case: mini-gda and NVSHMEM -rdc (lean builds; k_pc is
#           the same code in both flavors), nev 4 and 16
#   gctx    GDAKI with one context per CTA (528, no sharing): context-contention control
#   queues  NVSHMEM waiting vs queue count: 16/64/528 RC QPs per PE, compute nlive 16,
#           8 B, nev 0/16, absent/dormant/empty/active/wait, both builds, both flavors
set -uo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
JOBID=${JOBID:?}
OUT=${OUT:?}
STAGES=${STAGES:-"core kib7 pc queues"}
PASSES=${PASSES:-"1 2 3"}
O3LEGS="mgda_inst_O3 mgda_lean_O3 mproxy_inst_O3 mproxy_lean_O3 372r_inst_O3 372r_lean_O3 372i_inst_O3 372i_lean_O3 gin231_inst_O3 gin231_lean_O3"
COMMON="--seam-grid 528 --seam-tpb 256 --seam-iters 15 --seam-rounds 60000"
mkdir -p "$OUT/logs"
LOG="$OUT/logs/campaign.log"
echo "### campaign $(date -u +%FT%TZ) STAGES='$STAGES' PASSES='$PASSES' JOBID=$JOBID" >> "$LOG"
# Long-lived CPU telemetry on both nodes (effective frequency of the mini-proxy worker threads,
# user cycles per task-clock; kolyoz has no cpufreq sysfs). One 1 s perf sample per matching process every
# SAMPLE_S seconds, sampler pinned to far-socket cores 56-63 (workers use 8-11).
SAMPLER=${SAMPLER:-$HERE/../../scripts/validation/pibB/cpu_sampler.sh}
SPIDS=()
if [[ -z "${NO_SAMPLER:-}" ]]; then
  for node in ${INIT:-kolyoz59} ${TGT:-kolyoz58}; do
    srun --jobid=$JOBID -w $node -N1 -n1 --overlap --export=ALL taskset -c 56-63 bash "$SAMPLER" 'seam2_' "${SAMPLE_S:-30}" \
      </dev/null >> "$OUT/logs/cpu_telemetry_${node}.txt" 2>&1 &
    SPIDS+=($!)
  done
  echo "### sampler pids ${SPIDS[*]} interval=${SAMPLE_S:-30}s" >> "$LOG"
fi
trap '[[ ${#SPIDS[@]} -gt 0 ]] && kill ${SPIDS[@]} 2>/dev/null' EXIT

stage_run() {  # stage_run <tag> [env assignments...]
    local tag=$1; shift
    local copy="$OUT/logs/run_sec432.${tag}${SUFFIX_NAME:+.$SUFFIX_NAME}.sh"
    cp "$HERE/run_sec432.sh" "$copy"
    echo "### $(date -u +%T) stage=$tag $* copy=$(md5sum "$copy" | cut -c1-12)" >> "$LOG"
    env SEC432_HERE="$HERE" JOBID="$JOBID" OUT="$OUT" PASSES="$PASSES" TAG="$tag" STALL_S="${STALL_S:-90}" RETRIES="${RETRIES:-5}" "$@" bash "$copy" >> "$LOG" 2>&1
    local rc=$?
    echo "### $(date -u +%T) stage=$tag rc=$rc" >> "$LOG"
    return $rc
}

for st in $STAGES; do
    case $st in
      core)
        SUFFIX_NAME= stage_run core \
            SEAM="$COMMON --seam-callers c8,s16 --seam-bytes 8 --seam-nev 0,4,16 --seam-states absent,dormant,empty,active,wait --seam-splits 2,4" \
            LEGS="$O3LEGS mgda_inst_O2 mproxy_inst_O2" ;;
      kib7)
        SUFFIX_NAME= stage_run kib7 \
            SEAM="$COMMON --seam-callers c8,s16 --seam-bytes 7168 --seam-nev 0,4,16 --seam-states dormant,empty,active,wait" \
            LEGS="$O3LEGS" ;;
      pc)
        SUFFIX_NAME= stage_run pc \
            SEAM="$COMMON --seam-warm-min 10 --seam-pc 1 --seam-pc-nev 4,16" \
            LEGS="mgda_lean_O3 372r_lean_O3" ;;
      gctx)
        for nc in ${GCTX_LIST:-528}; do   # GCTX_LIST="32 528" runs the gate with both context counts
            SUFFIX_NAME=ctx$nc stage_run gctx SUFFIX=ctx$nc GIN_NCTX=$nc \
                SEAM="$COMMON --seam-callers c8,s16 --seam-bytes 8 --seam-nev 0,4,16 --seam-states dormant,empty,active,wait" \
                LEGS="gin231_inst_O3 gin231_lean_O3"
        done ;;
      queues)
        for rc in 16 64 528; do
            SUFFIX_NAME=rc$rc stage_run queues SUFFIX=rc$rc RC_PER_PE=$rc \
                SEAM="$COMMON --seam-callers c16 --seam-bytes 8 --seam-nev 0,16 --seam-states absent,dormant,empty,active,wait" \
                LEGS="372r_inst_O3 372r_lean_O3 372i_inst_O3 372i_lean_O3"
        done ;;
      *) echo "unknown stage $st" >> "$LOG" ;;
    esac
done
echo "### campaign done $(date -u +%FT%TZ)" >> "$LOG"
