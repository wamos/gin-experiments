#!/usr/bin/env bash
# run_sec62b_extra.sh -- sec62b proxy follow-ups the first pass made necessary.
#
# The tuned mini-proxy's round trip came out BELOW mini-gda's on pair A. Two
# controls separate the candidate explanations.
#
#   sqloc  mini-gda with --sq-loc host. In the shipped configuration the SQ,
#          the dbrec and the CQ live in GPU memory, so after the doorbell the
#          NIC must DMA-READ the WQE back across PCIe from GPU memory -- the
#          expensive direction. The proxy's WQE is built by the host in host
#          memory. If that read is the gap, moving mini-gda's SQ to host
#          memory closes it (at the cost of a slower issue, since the GPU's
#          WQE stores then go over PCIe). If it does not move, the gap is in
#          the doorbell/ordering path instead.
#
#   dep3   MGDA_STAGE_DEP=3: a __threadfence_system() after the doorbell store,
#          in the stage path. dep1/dep2 (a dbrec load) cost only ~0.2 us and
#          left the system-scope rows' `wait` ~1.1 us above the GPU-scope
#          rows' -- an acquire LOAD of the dbrec is satisfied out of L2 and
#          never waits for the separate MMIO store to reach the NIC, so it
#          bounds the thread's stall but cannot observe the drain. A
#          system-scope fence has to. If the doorbell stage then grows and the
#          wait falls by the same amount, the drain is real and merely
#          invisible to the thread; if the total grows instead, the fence is
#          adding work rather than exposing it.
#
#   numa   the floor proxy with its thread on the far socket (--cpu-base 40,
#          NUMA 1; mlx5_0 is NUMA 0). The floor number costs one busy core;
#          this says how much of it depends on that core being the right one.
#
# Usage: JOBID=<id> scripts/oneop/run_sec62b_extra.sh [OUT=<dir of the main pass>]
set -uo pipefail
HERE="$(cd "$(dirname "$0")/../.." && pwd)"
JOBID=${JOBID:-${SLURM_JOB_ID:-}}
PAIR=${PAIR:-kolyoz41,kolyoz58}
REPS=${REPS:-3}
ITERS=${ITERS:-5000}
RTT_ITERS=${RTT_ITERS:-5000}
MITERS=${MITERS:-20000}
MWARMUP=${MWARMUP:-1000}
NIC=${NIC:-mlx5_0}
DEV=${DEV:-auto}
STAMP=${STAMP:-$(date -u +%Y%m%dT%H%M%SZ)}
OUT=${OUT:-$HERE/results/sec62b/$STAMP}; mkdir -p "$OUT"
RAW="$OUT/raw_extra.log"
PAIRTAG=${PAIR//,/-}

SRUN="srun ${JOBID:+--jobid=$JOBID} --mpi=pmix -w $PAIR -N2 --ntasks-per-node=1 \
      --gpus-per-task=1 --overlap --export=ALL"
# 2026-09-14 (BIG-RERUN): INIT=<node> makes that node rank 0 via a hostfile, as in run_sec62b.sh.
if [[ -n "${INIT:-}" ]]; then
  _TGT=$(echo "$PAIR" | tr ',' '\n' | grep -v "^$INIT$" | head -1)
  printf '%s\n%s\n' "$INIT" "$_TGT" > "$OUT/hostfile_extra"; export SLURM_HOSTFILE="$OUT/hostfile_extra"
  SRUN="srun ${JOBID:+--jobid=$JOBID} --mpi=pmix -m arbitrary -N2 -n2 --ntasks-per-node=1 --gpus-per-task=1 --overlap --export=ALL"
fi
MPROXY=${MPROXY:-$HERE/Experiments/mproxy_bench}
MGDA=${MGDA:-$HERE/Experiments/mgda_bench}
FLOOR="--push plain --inline on --consumed-cache on --compl gpu --producer single"

LIB="$OUT/proxy.csv"; MLAT="$OUT/minigda_lat.csv"
STGDIR="$OUT/stages"; mkdir -p "$STGDIR"
for fpair in "$LIB:mode,host,transport,bytes,ctas,threads,iters,msgs,ms,mmps,gbps,p50_ns,p99_ns,pe,sm_mhz,min_ns,p10_ns,p90_ns,p999_ns,max_ns,mean_ns,p50_first_ns,bg_ctas,bg_mmps,rep,pair,stack,cfg" \
              "$MLAT:impl,host,mode,uar,fence,sqloc,inline,bytes,iter,dev_ns,wqe_ctr,spins,transport,dcts,submitters,db_order,poll_order,sm_mhz,gpu_bdf,nic,rep,pair,cell,cfg"; do
  fp=${fpair%%:*}; hd=${fpair#*:}; [[ -s "$fp" ]] || echo "$hd" > "$fp"
done

run_retry() {  # run_retry <outcsv> <grep-re> <suffix> -- <cmd...>
  local ocsv=$1 re=$2 sfx=$3; shift 3; [[ "$1" == "--" ]] && shift
  local before after a
  for a in 1 2; do
    before=$(wc -l < "$ocsv")
    ( timeout ${TO:-120} $SRUN "$@" </dev/null 2>>"$RAW" ) | grep -E "$re" | sed "s/\$/$sfx/" >> "$ocsv"
    after=$(wc -l < "$ocsv")
    [[ "$after" -gt "$before" ]] && return 0
    echo "### EMPTY attempt $a, retrying: $*" >> "$RAW"; sleep 5
  done
  echo "### GAVE UP: $*" >> "$RAW"; return 1
}

echo "== sec62b extra pair=$PAIR reps=$REPS -> $OUT" >&2
for r in $(seq 1 "$REPS"); do
  echo "===== REP $r/$REPS $(date -u +%H:%M:%S) =====" >&2
  for c in 5p2 2p1; do
    for LOC in gpu host; do
      for M in issue lat; do
        echo "### rep=$r minigda o$c sqloc=$LOC $M" >> "$RAW"
        run_retry "$MLAT" "^minigda" ",$r,$PAIRTAG,o$c,sq${LOC}_inline8" -- \
          "${MGDA}_o$c" --dev "$DEV" --sq-loc "$LOC" --mode "$M" --bytes 8 --inline on \
          --iters "$MITERS" --warmup "$MWARMUP" --stamp on
      done
      echo "### rep=$r minigda o$c sqloc=$LOC rtt" >> "$RAW"
      run_retry "$MLAT" "^minigda" ",$r,$PAIRTAG,o$c,sq${LOC}_rtt" -- \
        "${MGDA}_o$c" --dev "$DEV" --sq-loc "$LOC" --mode rtt \
        --iters "$RTT_ITERS" --warmup "$MWARMUP"
    done
  done
  # SQLOC_ONLY=1 (BIG-RERUN): only the queue-placement control above; dep3 and the floor NUMA cells are skipped.
  [[ -n "${SQLOC_ONLY:-}" ]] && continue
  for c in 0p0 5p2 2p1 1p1; do
    echo "### rep=$r minigda o$c dep3 stages" >> "$RAW"
    run_retry "$MLAT" "^minigda" ",$r,$PAIRTAG,o$c,dep3_stages8" -- \
      "${MGDA}_sdep3_o$c" --dev "$DEV" --mode lat --bytes 8 --inline on \
      --iters "$MITERS" --warmup "$MWARMUP" --stamp on --stages on \
      --stages-file "$STGDIR/dep3_o${c}_r${r}.csv"
    echo "### rep=$r minigda o$c dep3 no-stages control" >> "$RAW"
    run_retry "$MLAT" "^minigda" ",$r,$PAIRTAG,o$c,dep3_inline8" -- \
      "${MGDA}_sdep3_o$c" --dev "$DEV" --mode lat --bytes 8 --inline on \
      --iters "$MITERS" --warmup "$MWARMUP" --stamp on
  done
  for CB in 8 40; do
    for M in issue putc rtt; do
      echo "### rep=$r mproxy floor cpu-base=$CB $M" >> "$RAW"
      run_retry "$LIB" "^mproxy_" ",$r,$PAIRTAG,mproxy,numa${CB}_floor_$M" -- \
        "$MPROXY" --dev "$NIC" --buf gpu --cpu-base "$CB" --threads 1 --rings 1 --chain 1 \
        --mode "$M" --bytes 8 --iters "$ITERS" $FLOOR
    done
  done
done
echo "===== sec62b extra done $(date -u +%H:%M:%S) -> $OUT" >&2
grep -h "VALIDATE" "$RAW" | sed 's/.*VALIDATE //' | sort | uniq -c >&2
grep -ho 'numa=[0-9]* dev=[^ ]*' "$RAW" | sort | uniq -c >&2
