#!/usr/bin/env bash
# The mini-gda message-rate ladder, redone on the fast pair with the gpu-scope
# build (o5p2), three repeats, every cell wire-bracketed. Blocks:
#   A  floor validity      one QP: batch sweep, ordering builds, one thread
#                          over K QPs (--rr), S threads sharing one QP
#   B  batching / scaling  one thread per QP: packed (one warp, one SM) and
#                          one-QP-per-CTA ladders, batch sweep at 16 QPs
#   C  toward the ceiling  warp-coalesced shared QP (k_mgda_msgrate_warp, the
#                          NVSHMEM structure): threads per QP, QPs at 256
#                          threads, 512 threads fixed; NVSHMEM 3.7.2 reference
#   E2 thread-granular shared QP with a deferred doorbell (the negative control
#                          for C: flat in thread count)
#   A5 GDAKI per-put doorbell control (gin_bench)
# Initiator is rank 0 = kolyoz59 via an arbitrary-distribution hostfile (srun
# normalises -w, so `-w kolyoz59,kolyoz58` alone would make kolyoz58 rank 0).
# Usage: JOBID=<id> REPS=3 [ONLY='^(A1|C2)$'] [STAMP=...] scripts/rate/run_ladder.sh
set -uo pipefail
HERE="$(cd "$(dirname "$0")/../.." && pwd)"
JOBID=${JOBID:-${SLURM_JOB_ID:-}}
REPS=${REPS:-3}
INIT=${INIT:-kolyoz59}; TGT=${TGT:-kolyoz58}; PAIRTAG="$INIT-$TGT"
NIC=${NIC:-mlx5_0}
STAMP=${STAMP:-$(date -u +%Y%m%dT%H%M%SZ)}
OUT=${OUT:-$HERE/results/ladder/$STAMP}; mkdir -p "$OUT"; RAW="$OUT/raw.log"
ONLY=${ONLY:-}
BIN=${BIN:-$HOME/ladderbin}
MGDA=$BIN/mgda_bench; GIN=$BIN/gin_bench_231; NV=$BIN/ibgda_bench_372s
TO=${TO:-150}
# MAIN: the build every non-A2 mini-gda cell uses. 2026-09-11: o5p2d = gpu-scope
# release fence + relaxed MMIO doorbell with the doorbell-record store left
# weak (one release fence per doorbell); A2 adds the fenced-dbrec o5p2 rows.
MAIN=${MAIN:-o5p2d}
printf '%s\n%s\n' "$INIT" "$TGT" > "$OUT/hostfile"; export SLURM_HOSTFILE="$OUT/hostfile"
SRUN="srun ${JOBID:+--jobid=$JOBID} --mpi=pmix -m arbitrary -N2 -n2 --ntasks-per-node=1 \
      --gpus-per-task=1 --overlap --export=ALL"

MRATE="$OUT/minigda_rate.csv"
[[ -s "$MRATE" ]] || echo "impl,host,mode,uar,fence,sqloc,inline,bytes,qps,posts,batch,\
elapsed_ns,mops,sm_mhz,transport,dcts,submitters,db_order,poll_order,gpu_bdf,nic,rep,pair,cell,cfg" > "$MRATE"
LIB="$OUT/lib_rate.csv"
[[ -s "$LIB" ]] || echo "mode,host,transport,bytes,ctas,threads,iters,msgs,ms,mmps,gbps,p50_ns,p99_ns,pe,\
sm_mhz,min_ns,p10_ns,p90_ns,p999_ns,max_ns,mean_ns,p50_first_ns,bg_ctas,bg_mmps,rep,pair,cell,cfg" > "$LIB"
WIRE="$OUT/wire.csv"
[[ -s "$WIRE" ]] || echo "cellno,rep,pair,cell,cfg,when,host,ibdev,xmit_pkts,rcv_pkts" > "$WIRE"

CELL=${CELL0:-0}   # CELL0: continue numbering for makeup passes on an existing stamp
snap() {  # snap <when> <rep> <cell> <cfg>
  local when=$1 rep=$2 cell=$3 cfg=$4
  srun ${JOBID:+--jobid=$JOBID} -w "$INIT,$TGT" -N2 --ntasks-per-node=1 --overlap --export=ALL \
    bash -c "echo \"\$(hostname) \$(cat /sys/class/infiniband/$NIC/ports/1/counters/port_xmit_packets) \$(cat /sys/class/infiniband/$NIC/ports/1/counters/port_rcv_packets)\"" \
    </dev/null 2>/dev/null | while read -r h x r; do
      echo "$CELL,$rep,$PAIRTAG,$cell,$cfg,$when,$h,$NIC,$x,$r" >> "$WIRE"
    done
}
run_retry() {  # run_retry <outcsv> <grep-re> <suffix> -- <cmd...>
  local ocsv=$1 re=$2 sfx=$3; shift 3; [[ "$1" == "--" ]] && shift
  local before after a
  for a in 1 2; do
    before=$(wc -l < "$ocsv")
    ( timeout "$TO" $SRUN "$@" </dev/null 2>>"$RAW" ) \
      | grep -E "$re" | sed "s/\$/$sfx/" >> "$ocsv"
    after=$(wc -l < "$ocsv")
    [[ "$after" -gt "$before" ]] && return 0
    echo "### EMPTY attempt $a (timeout ${TO}s), retrying: $*" >> "$RAW"
    sleep 5
  done
  echo "### GAVE UP after 2 attempts: $*" >> "$RAW"
  return 1
}
want() { [[ -z "$ONLY" ]] || [[ "$1" =~ $ONLY ]]; }
MBASE="--dev auto --mode msgrate --bytes 8 --inline on --uar-per-qp on --stamp on"   # stamped per-QP validation (2026-09-11)
mg() {  # mg <rep> <cell> <cfg> <build> -- <args>
  local rep=$1 cell=$2 cfg=$3 build=$4; shift 4; [[ "$1" == "--" ]] && shift
  want "$cell" || return 0
  CELL=$((CELL + 1))
  echo "### cell=$CELL rep=$rep $cell/$cfg | ${MGDA}_$build $MBASE $*" >> "$RAW"
  snap pre "$rep" "$cell" "$cfg"
  run_retry "$MRATE" "^minigda" ",$rep,$PAIRTAG,$cell,$cfg" -- "${MGDA}_$build" $MBASE "$@"
  snap post "$rep" "$cell" "$cfg"
}
lib() {  # lib <rep> <cell> <cfg> <envfile|-> <grep-re> <ENV=..>... -- <bin+args>
  local rep=$1 cell=$2 cfg=$3 envf=$4 re=$5; shift 5
  local envs=(); while [[ "$1" != "--" ]]; do envs+=("$1"); shift; done; shift
  want "$cell" || return 0
  CELL=$((CELL + 1))
  echo "### cell=$CELL rep=$rep $cell/$cfg | ${envs[*]} $*" >> "$RAW"
  snap pre "$rep" "$cell" "$cfg"
  ( [[ "$envf" != - ]] && source "$HERE/$envf"
    for e in "${envs[@]}"; do export "$e"; done
    run_retry "$LIB" "$re" ",$rep,$PAIRTAG,$cell,$cfg" -- "$@" )
  snap post "$rep" "$cell" "$cfg"
}
# posts per thread for the shared-QP kernels: >= ~1 s of traffic at the top
ppt() { local s=$1; (( s >= 512 )) && echo 4096 || echo 16384; }

{
  echo "stamp=$STAMP pair=$PAIRTAG (initiator=$INIT rank0 via hostfile) jobid=$JOBID reps=$REPS nic=$NIC only=${ONLY:-all} main=$MAIN"
  echo "nvcc: $(nvcc --version | tail -1)"
  (cd "$BIN" && md5sum mgda_bench_o5p2 mgda_bench_o0p0 mgda_bench_o2p1 mgda_bench_o5p2d gin_bench_231 ibgda_bench_372s)
  echo "nvshmem env: $HERE/env/nvshmem372_env.sh"; grep NVSHMEM_HOME "$HERE/env/nvshmem372_env.sh"
} > "$OUT/versions.txt" 2>&1

for r in $(seq 1 "$REPS"); do
  echo "== rep $r  A $(date -u +%H:%M:%S)" >&2
  for B in 1 2 4 8 16 32 64 128 256; do mg "$r" A1 "${MAIN}_q1_b$B" $MAIN -- --qps 1 --batch $B --posts 65536; done
  for bld in o0p0 o2p1; do for B in 1 16; do
    mg "$r" A2 "${bld}_q1_b$B" $bld -- --qps 1 --batch $B --posts 65536
  done; done
  mg "$r" A2 "${MAIN}_q1_b1_uaroff" $MAIN -- --qps 1 --batch 1 --posts 65536 --uar-per-qp off
  for B in 1 16; do mg "$r" A2 "o5p2_q1_b$B" o5p2 -- --qps 1 --batch $B --posts 65536; done   # fenced dbrec store (two release fences per doorbell), vs MAIN
  for K in 1 2 4 8 32; do mg "$r" A3 "rr_q${K}_b1" $MAIN -- --qps $K --rr on --batch 1 --posts 65536; done
  for S in 1 4 32; do mg "$r" A4 "multi_q1_s${S}_b1" $MAIN -- --qps 1 --submitters $S --batch 1 --posts $((65536 * S)); done

  echo "== rep $r  B $(date -u +%H:%M:%S)" >&2
  for Q in 1 2 4 8 16 32; do for B in 1 16; do
    mg "$r" B1 "packed_q${Q}_b$B" $MAIN -- --packed on --qps $Q --batch $B --posts 65536
  done; done
  for Q in 1 2 4 8 16 32 64; do for B in 1 16; do
    mg "$r" B2 "cta_q${Q}_b$B" $MAIN -- --qps $Q --batch $B --posts 65536
  done; done
  for B in 2 4 8 32 64; do mg "$r" B4 "cta_q16_b$B" $MAIN -- --qps 16 --batch $B --posts 65536; done
  for B in 2 4 8 32 64; do mg "$r" B4 "packed_q32_b$B" $MAIN -- --packed on --qps 32 --batch $B --posts 65536; done

  echo "== rep $r  C $(date -u +%H:%M:%S)" >&2
  for S in 32 64 128 256 512 1024; do
    mg "$r" C1 "warp_q1_s${S}_b32" $MAIN -- --coalesce on --qps 1 --submitters $S --batch 32 --posts $(( $(ppt $S) * S ))
  done
  for B in 64 128; do
    mg "$r" C1 "warp_q1_s256_b$B" $MAIN -- --coalesce on --qps 1 --submitters 256 --batch $B --posts $((16384 * 256))
  done
  for Q in 2 4 8 16 32 64; do
    mg "$r" C2 "warp_q${Q}_s256_b32" $MAIN -- --coalesce on --qps $Q --submitters 256 --batch 32 --posts $((16384 * 256))
  done
  for QS in 1x512 2x256 4x128 8x64 16x32; do Q=${QS%x*}; S=${QS#*x}
    mg "$r" C3 "warp_q${Q}_s${S}_b32" $MAIN -- --coalesce on --qps $Q --submitters $S --batch 32 --posts $(( $(ppt $S) * S ))
  done

  echo "== rep $r  E2 $(date -u +%H:%M:%S)" >&2
  for S in 32 256; do for B in 16 32; do
    mg "$r" E2 "multi_q1_s${S}_b$B" $MAIN -- --qps 1 --submitters $S --batch $B --posts $(( $(ppt $S) * S ))
  done; done

  echo "== rep $r  libs $(date -u +%H:%M:%S)" >&2
  for C in 1 16 32; do
    lib "$r" C4 "nv372_rc${C}_c${C}_t256" env/nvshmem372_env.sh "^msgrate" \
      NVSHMEM_HCA_LIST=$NIC:1 NVSHMEM_IBGDA_NUM_RC_PER_PE=$C -- \
      "$NV" --mode msgrate --bytes 8 --iters 1000 --ctas $C --threads 256
  done
  lib "$r" A5 "gin_ctx16_c16_t8_disc1" - "^gin_" \
    NCCL_GIN_TYPE=3 OMPI_MCA_coll_hcoll_enable=0 NCCL_IB_HCA=$NIC -- \
    "$GIN" --mode msgrate --bytes 8 --iters 1000 --ctas 16 --threads 8 --contexts 16 --disc 1
done
echo "===== ladder done -> $OUT  validate-lines=$(grep -c VALIDATE "$RAW") mismatched-nonzero=$(grep -c 'mismatched=[1-9]' "$RAW") gaveup=$(grep -c 'GAVE UP' "$RAW")" >&2
