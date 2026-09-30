#!/usr/bin/env bash
# Makeups (2026-09-15) of the BIG-RERUN cells the paper quotes that stalled or gave up, on the same
# pair and direction (kolyoz59 initiator -> kolyoz58), the same binaries (~/bigbin2, md5-checked) and the same
# in-launch warm-up (BENCH_BOOST_MS=20000). The other stalled/handshake cells of the list are deliberately not
# repeated (IBRC put_lat 512 B / 7 KiB rep 3 have four valid reps; 59->58 loaded cells cannot replace Figure 1).
set -uo pipefail
E=$(cd "$(dirname "$0")/../../.." && pwd); cd "$E"
export JOBID=${JOBID:-1561452} BENCH_BOOST_MS=20000
R=results/bigrerun; S41=$R/sec41_20260915T005320Z; S42=$R/sec42_20260915T095029Z
LOG=$R/makeups_0915.log
log() { echo "== $* $(date -u +%FT%TZ)" | tee -a "$LOG"; }
if ( cd ~/bigbin2 && md5sum -c MD5SUMS --quiet ) >> "$LOG" 2>&1; then log "bigbin2 md5 ok"; else log "bigbin2 md5 MISMATCH"; exit 1; fi

# 1. sec62 GAVE UP cells: mini-gda o1p1 lat rep 2, mini-gda o5p2d rtt rep 3, NVSHMEM rc2 rtt rep 3
log "sec62 makeup start"
TO=300 PAIR=kolyoz58,kolyoz59 INIT=kolyoz59 scripts/oneop/run_sec62_makeup.sh "$S41/sec62" >> "$LOG" 2>&1
log "sec62 makeup done"

# 2. queue placement: mini-gda o2p1 --sq-loc gpu issue, rep 1 (both 120 s attempts printed nothing)
OUT=$S41/sec62b; printf 'kolyoz59\nkolyoz58\n' > "$OUT/hostfile_makeup"
cnt() { awk -F, '$3=="issue" && /,1,kolyoz58-kolyoz59,o2p1,sqgpu_inline8$/' "$OUT/minigda_lat.csv" | wc -l; }
before=$(cnt)
for a in 1 2 3; do
  tmp=$(mktemp)
  echo "### sqloc makeup attempt $a $(date -u +%FT%TZ)" >> "$OUT/raw_makeup.log"
  SLURM_HOSTFILE=$OUT/hostfile_makeup timeout 300 srun --jobid=$JOBID --mpi=pmix -m arbitrary -N2 -n2 --ntasks-per-node=1 \
    --gpus-per-task=1 --overlap --export=ALL \
    "$HOME/bigbin2/mgda_bench_o2p1" --dev auto --sq-loc gpu --mode issue --bytes 8 --inline on --iters 20000 --warmup 1000 --stamp on \
    </dev/null 2>>"$OUT/raw_makeup.log" | grep '^minigda' > "$tmp"
  n=$(wc -l < "$tmp"); echo "### attempt $a rows=$n" >> "$OUT/raw_makeup.log"
  if [[ $n -gt 0 ]]; then sed 's/$/,1,kolyoz58-kolyoz59,o2p1,sqgpu_inline8/' "$tmp" >> "$OUT/minigda_lat.csv"; rm -f "$tmp"; break; fi
  rm -f "$tmp"; sleep 10
done
log "sqloc makeup: issue rows rep1 before=$before after=$(cnt)"

# 3. sec42 payload: GIN Proxy nthr4_ctx4 msgrate 7168 B, rep 1 (two startup stalls). Copy of
# run_sec43.sh: cell numbers continue after the stamp's last cell (961), provenance files get a suffix.
log "sec42 r5 ginproxy 7 KiB makeup start"
OUT=$S42 BIN=$HOME/bigbin2 PAIR=kolyoz58,kolyoz59 INIT=kolyoz59 REPS=1 LEGS=r5 BYTES=7168 \
  ONLY='^r5/ginproxy/nthr4_ctx4/msgrate$' MGDA=$HOME/bigbin2/mgda_bench_o5p2d MTAG=o5p2d STAMP=makeup0915 \
  STALL_S=90 CELL0=961 PROV_SFX=_makeup0915 \
  "$E/scripts/validation/pibB/run_sec43_makeup0915.sh" >> "$LOG" 2>&1
log "sec42 makeup done: $(tail -1 $S42/cells.csv | cut -d, -f1-14)"
log "ALL MAKEUPS DONE"
