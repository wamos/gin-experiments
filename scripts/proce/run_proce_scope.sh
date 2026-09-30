#!/usr/bin/env bash
# P-RoCE T2 (2026-09-16): matched completion-scope sweep. The same internal
# put for all-QP and single-QP quiet across the QP-count sweep (1/2/4/8/16/32
# RC QPs).
#
# Same internal put (nvshmemi_ibgda_rma_nbi, one thread, 8 B), completion
# varied, RC QPs per peer swept 1..32:
#   NVSHMEM 3.7.2 (current): internal_lat (all-QP quiet), internal_uvlat
#     (DeepEP's ported poll on the QP the put used), internal_uqlat (stock
#     ibgda_quiet on that QP); plus public put_lat and rtt as context.
#     3.7.2 round-robins the default put over the RCs, hence the used-QP
#     kernels (ibgda_bench.cu, "P-RoCE T2").
#   NVSHMEM 3.4.5 (replica of the P-IB appendix figure, a4pass1): the same
#     modes as that campaign, internal_lat / internal_vlat / internal_sqlat /
#     put_lat / rtt, RC_MAP_BY=cta (CTA 0 -> QP 0).
# Flags as a4pass1: --bytes 8 --iters 5000 --warmup 1000 --boost-ms 200.
# Single node, PE0 = GPU4+NIC4, PE1 = GPU5+NIC5 (env/proce_rank_wrap.sh).
#
#   [REPS=3] [RCS="1 2 4 8 16 32"] [VERS="372 345"] [DRY=1] scripts/proce/run_proce_scope.sh
set -uo pipefail
HERE="$(cd "$(dirname "$0")/../.." && pwd)"
cd "$HERE"
source env/proce_env.sh
B=${B:-$HOME/proce_bin/b2}
REPS=${REPS:-3}
RCS=${RCS:-"1 2 4 8 16 32"}
VERS=${VERS:-"372 345"}
SEED=${SEED:-2026091602}
STAMP=${STAMP:-$(date -u +%Y%m%dT%H%M%SZ)}
OUT=${OUT:-$HERE/results/proce/t2_scope/$STAMP}
export PROCE_GPUS=${PROCE_GPUS:-4,5} PROCE_NICS=${PROCE_NICS:-4,5}
NICDEVS=(rocep198s0 rocep199s0)
L345=${L345:-$HOME/tools/libs345/lib/python3.10/site-packages/nvidia/nvshmem}
FL="--bytes 8 --iters 5000 --warmup 1000 --boost-ms 200"

# cell|version|env|binary args
CELLS=()
for V in $VERS; do for RC in $RCS; do
  if [[ $V == 372 ]]; then
    E="NVSHMEM_IBGDA_NUM_RC_PER_PE=$RC"
    for M in internal_lat internal_uvlat internal_uqlat put_lat rtt; do
      CELLS+=("v372_rc${RC}_$M|372|$E|$B/ibgda_bench_int --mode $M $FL"); done
  else
    E="NVSHMEM_IBGDA_NUM_RC_PER_PE=$RC NVSHMEM_IBGDA_RC_MAP_BY=cta LD_LIBRARY_PATH=$L345/lib:$MPI_HOME/lib:${CUDA_HOME:-/usr/local/cuda}/lib64 NVSHMEM_BOOTSTRAP_MPI_PLUGIN=$L345/lib/nvshmem_bootstrap_mpi.so.3 NVSHMEM_HOME=$L345"
    for M in internal_lat internal_vlat internal_sqlat put_lat rtt; do
      CELLS+=("v345_rc${RC}_$M|345|$E|$B/ibgda_bench_int345 --mode $M $FL"); done
  fi
done; done

shuf_seeded() { python3 -c "import random,sys; r=random.Random(int(sys.argv[1])); x=sys.argv[2:]; r.shuffle(x); print(' '.join(x))" "$@"; }

if [[ -n "${DRY:-}" ]]; then
  for r in $(seq 1 "$REPS"); do for i in $(shuf_seeded "$SEED$r" $(seq 0 $((${#CELLS[@]} - 1)))); do
    echo "rep=$r ${CELLS[$i]}"; done; done
  exit 0
fi

mkdir -p "$OUT/raw"
LIB="$OUT/lib.csv"; WIRE="$OUT/wire.csv"; CELLCSV="$OUT/cells.csv"
echo "mode,host,transport,bytes,ctas,threads,iters,msgs,ms,mmps,gbps,p50_ns,p99_ns,pe,sm_mhz,min_ns,p10_ns,p90_ns,p999_ns,max_ns,mean_ns,p50_first_ns,bg_ctas,bg_mmps,x1,x2,x3,x4,x5,rep,version,rc,cell" > "$LIB"
echo "cellno,rep,cell,when,dev,xmit_pkts,rcv_pkts" > "$WIRE"
echo "cellno,rep,cell,version,rc,attempt,rc_exit,rows,valid,reason,start_utc,secs" > "$CELLCSV"
{
  echo "stamp=$STAMP host=$(hostname) reps=$REPS rcs=$RCS vers=$VERS seed=$SEED gpus=$PROCE_GPUS nics=$PROCE_NICS"
  echo "git=$(git rev-parse --short HEAD) dirty=$(git status --porcelain | wc -l)"
  echo "driver=$(head -1 /proc/driver/nvidia/version)"
  ${CUDA_HOME:-/usr/local/cuda}/bin/nvcc --version | tail -2
  sha256sum "$B"/ibgda_bench_int "$B"/ibgda_bench_int345 "$B"/source/*
  cat "$B"/ibgda_bench_int.command; echo; cat "$B"/ibgda_bench_int345.command; echo
  ~/tools/libs/bin/pip list 2>/dev/null | grep -i nvshmem
  ~/tools/libs345/bin/pip list 2>/dev/null | grep -i nvshmem
  env | grep -E '^(NVSHMEM|NCCL|PROCE|OMPI)_' | sort
} > "$OUT/manifest.txt" 2>&1

idle() {
  local uu; uu=$(nvidia-smi --query-gpu=index,uuid --format=csv,noheader | awk -F', ' -v L=",$PROCE_GPUS," 'index(L, ","$1",") {print $2}')
  ! nvidia-smi --query-compute-apps=gpu_uuid --format=csv,noheader | grep -q -F -f <(echo "$uu")
}
snap() { local k d; for k in 0 1; do d=${NICDEVS[$k]}
  echo "$CELLNO,$r,$name,$1,$d,$(cat /sys/class/infiniband/$d/ports/1/counters/port_xmit_packets),$(cat /sys/class/infiniband/$d/ports/1/counters/port_rcv_packets)" >> "$WIRE"; done; }

CELLNO=0
echo "start $(date -u +%T) cells=${#CELLS[@]} reps=$REPS" >> "$OUT/run.log"
for r in $(seq 1 "$REPS"); do
  for i in $(shuf_seeded "$SEED$r" $(seq 0 $((${#CELLS[@]} - 1)))); do
    IFS='|' read -r name ver envs cmd <<< "${CELLS[$i]}"
    rcn=${name#*_rc}; rcn=${rcn%%_*}
    CELLNO=$((CELLNO + 1))
    for a in 1 2; do
      w=0; until idle; do sleep 10; w=$((w + 10)); [[ $w -ge 1800 ]] && break; done
      t0=$(date +%s); st=$(date -u +%FT%TZ)
      log="$OUT/raw/c${CELLNO}_r${r}_${name}_a$a"
      snap pre
      ( for e in $envs; do export "$e"; done
        env/proce_launch.sh 2 240 $cmd > "$log.out" 2> "$log.err" ); rcx=$?
      snap post
      mode=${cmd#*--mode }; mode=${mode%% *}
      rows=$(grep -cE "^$mode," "$log.out")
      grep -E "^$mode," "$log.out" | sed "s/\$/,$r,$ver,$rcn,$name/" >> "$LIB"
      valid=1 reason=ok
      grep -q "error=800" "$log.err" "$log.out" && { valid=0; reason=error800; }
      grep -qE "mismatched=[1-9]" "$log.err" "$log.out" && { valid=0; reason=validate; }
      grep -qE "\] ERROR" "$log.err" "$log.out" && { valid=0; reason=engagement; }
      [[ $rows -eq 0 ]] && { valid=0; reason="norow_rc$rcx"; }
      echo "$CELLNO,$r,$name,$ver,$rcn,$a,$rcx,$rows,$valid,$reason,$st,$(( $(date +%s) - t0 ))" >> "$CELLCSV"
      [[ $rows -gt 0 ]] && break
      sleep 5
    done
  done
done
echo "done $(date -u +%T) cells=$CELLNO" >> "$OUT/run.log"
