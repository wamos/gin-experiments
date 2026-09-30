#!/usr/bin/env bash
# run_bigrerun_night.sh -- BIG-RERUN unattended chain (2026-09-15): every leg with warm-up, the latency
# measurements included. Waits for ~/bigbin2 (in-launch BENCH_BOOST_MS builds), stops the warm check after
# its first repeat, calibrates the boost duration, then runs every leg with BENCH_BOOST_MS exported:
#   1 step 1 (IBRC payload + new GDAKI, REPS=5)  2 cost of one operation (run_bigrerun_sec41.sh, REPS=3)
#   3 remaining proxy legs (run_sec43.sh r4 r5 r3 r2, REPS=3)  4 library rate points (run_rate_ctas.sh, REPS=3)
set -uo pipefail
HERE="$(cd "$(dirname "$0")/../.." && pwd)"; cd "$HERE"
export JOBID=1561452 PATH=${CUDA_HOME:-/usr/local/cuda}/bin:$PATH
BIN2=$HOME/bigbin2; R=results/bigrerun; LOG=$R/night.log
log() { echo "== $* $(date -u +%T)" | tee -a "$LOG"; }
log "night chain start"
while [ ! -f $BIN2/.build_ok ]; do [ -f $BIN2/.build_failed ] && { log "BUILD FAILED - stopping"; exit 1; }; sleep 30; done
log "build ok"
WS=20260914T212338Z
while pgrep -f 'bash \./run_bigrerun_warmchec[k]' >/dev/null && ! grep -q '===== REP 2/2' $R/warmcheck_$WS.log; do sleep 20; done
P=$(pgrep -f 'bash \./run_bigrerun_warmchec[k]' | head -1)
if [ -n "$P" ]; then
  PG=$(ps -o pgid= -p $P | tr -d ' '); kill -TERM -- -$PG 2>/dev/null; sleep 5; pkill -KILL -g $PG 2>/dev/null
  for p in $(pgrep -f 'srun --jobid=1561452 -w kolyoz5[89] -N1 -n1'); do kill -INT $p 2>/dev/null; done
  log "warm check stopped after rep 1 (stamp $WS)"
fi
sleep 30
# ---- 1: boost calibration ----
S=$(date -u +%Y%m%dT%H%M%SZ); echo $S > $R/.bcal_stamp
BIN=$BIN2 PAIR=kolyoz58,kolyoz59 INIT=kolyoz59 REPS=2 LEGS="bcal smoke" STAMP=$S STALL_S=90 scripts/bigrerun/run_bigrerun_bcal.sh > $R/bcal_$S.log 2>&1
med() { awk -F, -v c="boost$1" 'NR>1 && $33==c {print $10}' $R/bcal_$S/e2.csv | sort -g | awk '{a[NR]=$1} END{if(NR==0){print 0} else if(NR%2){print a[(NR+1)/2]} else {print (a[NR/2]+a[NR/2+1])/2}}'; }
M0=$(med 0); M5=$(med 5000); M10=$(med 10000); M20=$(med 20000)
BOOST=20000
awk -v a=$M5 -v b=$M20 'BEGIN{exit !(b>=3.0 && a>=0.92*b)}' && BOOST=5000 || { awk -v a=$M10 -v b=$M20 'BEGIN{exit !(b>=3.0 && a>=0.92*b)}' && BOOST=10000; }
log "boost calibration: IBRC M msg/s boost0=$M0 5s=$M5 10s=$M10 20s=$M20 -> BENCH_BOOST_MS=$BOOST; smoke invalid=$(awk -F, 'NR>1 && $11==0' $R/bcal_$S/cells.csv | wc -l) boost_done=$(grep -c BOOST_DONE $R/bcal_$S/raw.log)"
export BENCH_BOOST_MS=$BOOST
# ---- 2: step 1 ----
S=$(date -u +%Y%m%dT%H%M%SZ); echo $S > $R/.first_stamp; log "step1 start stamp=$S"
BIN=$BIN2 PAIR=kolyoz58,kolyoz59 INIT=kolyoz59 REPS=5 LEGS="g_ibrc g_gdaki" STAMP=$S STALL_S=90 scripts/bigrerun/run_bigrerun_first.sh > $R/first_$S.log 2>&1
log "step1 done: $(tail -1 $R/first_$S.log)"
# ---- 3: cost of one operation (sec41) ----
S=$(date -u +%Y%m%dT%H%M%SZ); echo $S > $R/.sec41_stamp; log "sec41 start stamp=$S"
B=$BIN2 REPS=3 STAMP=$S scripts/bigrerun/run_bigrerun_sec41.sh > $R/sec41_$S.log 2>&1
log "sec41 done"
# ---- 4: remaining proxy legs (sec42) ----
S=$(date -u +%Y%m%dT%H%M%SZ); echo $S > $R/.sec42_stamp; log "sec42 start stamp=$S"
OUT=$R/sec42_$S BIN=$BIN2 PAIR=kolyoz58,kolyoz59 INIT=kolyoz59 REPS=3 LEGS="r4 r5 r3 r2" MGDA=$BIN2/mgda_bench_o5p2d MTAG=o5p2d STAMP=$S STALL_S=90 scripts/proxies/run_sec43.sh > $R/sec42_$S.log 2>&1
log "sec42 done: $(tail -2 $R/sec42_$S.log | head -1)"
# ---- 5: library rate points ----
S=$(date -u +%Y%m%dT%H%M%SZ); log "rate_ctas start stamp=$S"
OUT=$R/rate_ctas_$S BIN=$BIN2 GINT=$BIN2/gin_bench_231s PAIR=kolyoz58,kolyoz59 INIT=kolyoz59 REPS=3 STAMP=$S scripts/rate/run_rate_ctas.sh > $R/rate_ctas_$S.log 2>&1
log "rate_ctas done"
log "night chain ALL DONE"
