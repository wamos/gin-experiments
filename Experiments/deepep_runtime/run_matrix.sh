#!/usr/bin/env bash
# Bounded measurement matrix: outer repeats are the independent unit; inside each
# repeat the four (variant, transport) launches run in an order rotated by the repeat index.
#
#   JOBID=<job> [NODES=kolyoz58,kolyoz59] [TOKENS="128"] [REPEATS=5] [REP0=1] [CELLS="A:nvl I:nvl A:rdma I:rdma"] ./run_matrix.sh
#
# A launches: --modes A; I launches: --modes $IMODES plus the timer probe. Both run the census block.
set -u
HERE=$(cd "$(dirname "$0")" && pwd)
JOBID=${JOBID:?}
NODES=${NODES:-kolyoz58,kolyoz59}
TOKENS=${TOKENS:-128}
REPEATS=${REPEATS:-5}
REP0=${REP0:-1}
CELLS=(${CELLS:-A:nvl I:nvl A:rdma I:rdma})
IMODES=${IMODES:-B,C,D8,D32,DE8,CD8,F}
# --settle 8: mlx5 hw_counters (rx_write/atomic_requests) refresh lazily; port_* counters update within 2 s
COMMON=${COMMON:---warmup 50 --timed 60 --block 10 --kineto-per-mode 30 --census 20 --validate 2 --settle 8}
export JOBID NODES
echo "matrix start $(date -u +%FT%TZ) nodes $NODES tokens '$TOKENS' repeats $REP0..$((REP0 + REPEATS - 1)) cells '${CELLS[*]}' imodes $IMODES"
for t in $TOKENS; do
  for rep in $(seq $REP0 $((REP0 + REPEATS - 1))); do
    n=${#CELLS[@]}
    for k in $(seq 0 $((n - 1))); do
      cell=${CELLS[$(( (k + rep) % n ))]}
      v=${cell%%:*} m=${cell#*:}
      if [[ $v == A ]]; then a="--modes A $COMMON"; else a="--modes $IMODES --timer-probe $COMMON"; fi
      VARIANT=$v MODE=$m TOKENS=$t REP=$rep ARGS="$a" "$HERE/run_rt.sh" || echo "   !! $v $m t$t r$rep failed"
    done
  done
done
echo "matrix done $(date -u +%FT%TZ)"
