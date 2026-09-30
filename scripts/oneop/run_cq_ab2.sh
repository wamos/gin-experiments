#!/usr/bin/env bash
# run_cq_ab.sh -- A/B/C on the CQ consumer-index doorbell record, o5p2d build,
# kolyoz59 -> kolyoz58, 8 B inline, 3 reps each, interleaved:
#   A ~/ladderbin3  ordered store after every completion (campaign 3 build;
#                   NO end-of-iteration drain)
#   B ~/ladderbin5  no store + end-of-iteration drain (2026-09-11 16:58 build)
#   C ~/ladderbin6  plain unordered store + end-of-iteration drain
#   D ~/ladderbin4  no store, NO drain
# pass 2: A, D, E ~/ladderbin7 plain store + no drain, G ~/ladderbin9 no store +
#   untimed ordered store to a scratch word, I ~/ladderbin10 mmio store (no
#   fence) to the CQ record; 2 reps
# Cells: issue, lat (stamped), rtt, rtt +50 us gate (rep 1 only).
set -uo pipefail
HERE="$(cd "$(dirname "$0")/../.." && pwd)"; cd "$HERE"
JOBID=${JOBID:-1554337}
OUT=${OUT:-$HERE/results/sec62/cq_ab2_$(date -u +%Y%m%dT%H%M%SZ)}; mkdir -p "$OUT"
printf 'kolyoz59\nkolyoz58\n' > "$OUT/hostfile"; export SLURM_HOSTFILE="$OUT/hostfile"
SR="srun --jobid=$JOBID --mpi=pmix -m arbitrary -N2 -n2 --ntasks-per-node=1 --gpus-per-task=1 --overlap --export=ALL"
CSV="$OUT/minigda_lat.csv"; echo "impl,host,mode,uar,fence,sqloc,inline,bytes,iter,dev_ns,wqe_ctr,spins,transport,dcts,submitters,db_order,poll_order,sm_mhz,gpu_bdf,nic,rep,variant,cfg" > "$CSV"
run() {  # run <variant> <bindir> <rep> <cfg> -- <args...>
  local v=$1 bd=$2 rep=$3 cfg=$4; shift 4; [[ "$1" == "--" ]] && shift
  echo "### $v $bd rep=$rep $cfg | $*" >> "$OUT/raw.log"
  ( timeout 240 $SR $bd/mgda_bench_o5p2d --dev auto "$@" 2>>"$OUT/raw.log" ) </dev/null | grep ^minigda | sed "s/\$/,$rep,$v,$cfg/" >> "$CSV"
}
for rep in 1 2; do
  for V in "A:$HOME/ladderbin3" "D:$HOME/ladderbin4" "E:$HOME/ladderbin7" "G:$HOME/ladderbin9" "I:$HOME/ladderbin10"; do
    v=${V%%:*}; bd=${V#*:}
    run $v $bd $rep issue -- --mode issue --bytes 8 --inline on --iters 10000 --warmup 1000 --stamp on
    run $v $bd $rep lat   -- --mode lat   --bytes 8 --inline on --iters 10000 --warmup 1000 --stamp on
    run $v $bd $rep rtt   -- --mode rtt --iters 5000 --warmup 500
    [[ $rep -eq 1 ]] && run $v $bd $rep rtt_d50u -- --mode rtt --iters 2000 --warmup 200 --resp-delay-ns 50000
  done
done
grep -c "mismatched=0" "$OUT/raw.log"; grep -c "mismatched=[1-9]" "$OUT/raw.log"
echo "===== cq_ab2 done -> $OUT"
