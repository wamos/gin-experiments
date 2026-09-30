#!/usr/bin/env bash
# run_r5_ladder.sh -- ladder placement rerun: repeat the variable 64-QP placements over
# 2/4/8/16 SMs in randomized order with fixed clocks and a pinned pair; record actual SM placement
# and retain every run. Keep the B5 and C5 placement sweeps identifiable rather than silently
# pooling them. Rerun the missing repeat 1 of B2/cta-q16-b16.
#
# What this runner does and does not do:
#   randomized order   yes -- the 23 cells of a pass are shuffled (seed recorded per pass)
#   pinned pair        yes -- kolyoz59 (rank 0) -> kolyoz58, arbitrary-distribution hostfile
#   retain every run   yes -- every attempt is appended and counted in cells.csv
#   B5/C5 identifiable yes -- the block tag is a column, never pooled
#   B2 makeup          yes -- cta_q16_b16, the cell that has only repeats 2 and 3 in the canonical
#                      CSV (results/ladder/20260911T185327Z)
#   actual SM placement yes, by probe -- mgda_bench has no %smid and must not be modified, so
#                      ladder_smid_probe (~/r5bin/smid_probe) launches the same grid geometry next
#                      to each cell and records which SM each block landed on
#   fixed clocks       NOT POSSIBLE on kolyoz: `nvidia-smi -lgc` is denied for unprivileged users
#                      The substitute is the in-kernel sm_mhz column, recorded per
#                      cell, whose spread is reported with the results.
#
# Binary: ~/ladderbin4/mgda_bench_o5p2d, md5 094e4666..., the exact build behind the canonical
# ladder stamp, so these rows are directly comparable with it.
#
#   JOBID=<id> [REPS=3] [SEED0=1] [DRY=1] ./run_r5_ladder.sh
set -uo pipefail
HERE=${SEC43_HERE:-$(cd "$(dirname "$0")/../../.." && pwd)}  # repo root: writes results/
JOBID=${JOBID:-${SLURM_JOB_ID:-}}; REPS=${REPS:-3}; SEED0=${SEED0:-1}
INIT=${INIT:-kolyoz59}; TGT=${TGT:-kolyoz58}; PAIRTAG="$INIT-$TGT"; NIC=${NIC:-mlx5_0}
STAMP=${STAMP:-$(date -u +%Y%m%dT%H%M%SZ)}
OUT=${OUT:-$HERE/results/ladder_placement/$STAMP}; mkdir -p "$OUT"; RAW="$OUT/raw.log"
MGDA=${MGDA:-$HOME/ladderbin4/mgda_bench_o5p2d}
PROBE=${PROBE:-$HOME/r5bin/smid_probe}
TO=${TO:-150}
printf '%s\n%s\n' "$INIT" "$TGT" > "$OUT/hostfile"; export SLURM_HOSTFILE="$OUT/hostfile"
SRUN="srun ${JOBID:+--jobid=$JOBID} --mpi=pmix -m arbitrary -N2 -n2 --ntasks-per-node=1 \
      --gpus-per-task=1 --overlap --export=ALL"
MRATE="$OUT/minigda_rate.csv"
[[ -s "$MRATE" ]] || echo "impl,host,mode,uar,fence,sqloc,inline,bytes,qps,posts,batch,\
elapsed_ns,mops,sm_mhz,transport,dcts,submitters,db_order,poll_order,gpu_bdf,nic,rep,pair,cell,cfg" > "$MRATE"
SMID="$OUT/smid.csv"; [[ -s "$SMID" ]] || echo "cell,rep,block,cfg,ctas,tpb,probe_rep,distinct_sms,smids" > "$SMID"
CELLS="$OUT/cells.csv"; [[ -s "$CELLS" ]] || echo "cell,rep,order,block,cfg,ctas,tpb,rows,attempts,secs,cmd" > "$CELLS"
WIRE="$OUT/wire.csv"; [[ -s "$WIRE" ]] || echo "cell,rep,pair,block,cfg,when,host,nic,xmit_pkts,rcv_pkts" > "$WIRE"
CELL=0
snap() { local when=$1 rep=$2 blk=$3 cfg=$4
  srun ${JOBID:+--jobid=$JOBID} -w "$INIT,$TGT" -N2 --ntasks-per-node=1 --overlap --export=ALL \
    bash -c "echo \"\$(hostname) \$(cat /sys/class/infiniband/$NIC/ports/1/counters/port_xmit_packets) \$(cat /sys/class/infiniband/$NIC/ports/1/counters/port_rcv_packets)\"" \
    </dev/null 2>/dev/null | while read -r h x r; do echo "$CELL,$rep,$PAIRTAG,$blk,$cfg,$when,$h,$NIC,$x,$r" >> "$WIRE"; done; }
MBASE="--dev auto --mode msgrate --bytes 8 --inline on --uar-per-qp on --stamp on"
# cell <rep> <order> <block> <cfg> <ctas> <tpb> -- <mgda args...>
run_cell() {
  local rep=$1 ord=$2 blk=$3 cfg=$4 ctas=$5 tpb=$6; shift 6; [[ "$1" == "--" ]] && shift
  CELL=$((CELL + 1))
  if [[ -n "${DRY:-}" ]]; then echo "$CELL,$rep,$ord,$blk,$cfg,$ctas,$tpb,,,,\"$*\"" >> "$OUT/plan.csv"; return 0; fi
  echo "### cell=$CELL rep=$rep t_start=$(date -u +%s) order=$ord $blk/$cfg ctas=$ctas tpb=$tpb | $MGDA $MBASE $*" >> "$RAW"
  echo "== c$CELL r$rep #$ord $blk/$cfg $(date -u +%H:%M:%S)" >&2
  snap pre "$rep" "$blk" "$cfg"
  local t0=$SECONDS a before after rows=0
  for a in 1 2; do
    before=$(wc -l < "$MRATE")
    ( timeout "$TO" $SRUN "$MGDA" $MBASE "$@" </dev/null 2>>"$RAW" ) | grep -E "^minigda" | sed "s/\$/,$rep,$PAIRTAG,$blk,$cfg/" >> "$MRATE"
    after=$(wc -l < "$MRATE"); rows=$((after - before))
    [[ $rows -gt 0 ]] && break
    echo "### EMPTY attempt $a (timeout ${TO}s), retrying" >> "$RAW"; sleep 5
  done
  # actual SM placement for this geometry, measured next to the cell, never inside it
  srun ${JOBID:+--jobid=$JOBID} -w "$INIT" -N1 -n1 --overlap --export=ALL "$PROBE" "$ctas" "$tpb" 3 </dev/null 2>>"$RAW" \
    | awk -F, -v c="$CELL" -v r="$rep" -v b="$blk" -v g="$cfg" '{print c","r","b","g","$2","$3","$4","$5","$6}' >> "$SMID"
  snap post "$rep" "$blk" "$cfg"
  echo "$CELL,$rep,$ord,$blk,$cfg,$ctas,$tpb,$rows,$a,$((SECONDS - t0)),\"$*\"" >> "$CELLS"
}
{ echo "stamp=$STAMP pair=$PAIRTAG jobid=$JOBID reps=$REPS nic=$NIC seed0=$SEED0"
  echo "mgda: $(md5sum "$MGDA")"; echo "probe: $(md5sum "$PROBE")"
  echo "git: $(git -C "$HERE" rev-parse --short HEAD) dirty=$(git -C "$HERE" status --porcelain | wc -l)"
  echo "clocks: nvidia-smi -lgc denied for unprivileged users on kolyoz; sm_mhz recorded per cell"
} > "$OUT/versions.txt" 2>&1
# ---- cell list: B5 (64 QPs over C CTAs), C5 (32 QPs per CTA), B2 makeup ----
SPECS=()
for C in 1 2 4 8 16 32 64; do for B in 1 16; do
  SPECS+=("B5|packed_q64_c${C}_b${B}|$C|$((64 / C))|--packed on --ctas $C --qps 64 --batch $B --posts 65536")
done; done
for N in 1 2 4 8; do for B in 1 16; do
  SPECS+=("C5|packed_q$((32 * N))_c${N}_b${B}|$N|32|--packed on --ctas $N --qps $((32 * N)) --batch $B --posts 65536")
done; done
SPECS+=("B2|cta_q16_b16|16|1|--qps 16 --batch 16 --posts 65536")
echo "== ladder placement: ${#SPECS[@]} cells x $REPS passes, randomized -> $OUT" >&2
for r in $(seq 1 "$REPS"); do
  SEED=$((SEED0 + r))
  echo "### pass=$r shuffle_seed=$SEED $(date -u +%FT%TZ)" >> "$RAW"
  ord=0
  while IFS= read -r spec; do
    ord=$((ord + 1))
    IFS='|' read -r blk cfg ctas tpb args <<< "$spec"
    run_cell "$r" "$ord" "$blk" "$cfg" "$ctas" "$tpb" -- $args
  done < <(printf '%s\n' "${SPECS[@]}" | shuf --random-source=<(yes "$SEED"))
done
echo "===== ladder placement done $(date -u +%H:%M:%S) -> $OUT" >&2
echo "-- cells: $(($(wc -l < "$CELLS") - 1)), empty: $(awk -F, 'NR>1 && $8==0' "$CELLS" | wc -l)" >&2
