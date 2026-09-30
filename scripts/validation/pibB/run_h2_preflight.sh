#!/usr/bin/env bash
# H2 preflight (2026-09-15): does NVSHMEM's CPU-assisted doorbell handler actually
# engage on P-IB? An earlier run logged "NIC handler will be CPU with gdrcopy backend" with a msgrate identical
# to the GPU handler (to 0.06 %) and a hanging put_lat on NVSHMEM 3.4.5. Before any 4-node role/reuse comparison the
# handler must be shown to change the doorbell path. Two PEs (INIT -> TGT), one GPU/NIC each.
#
# Matrix (REPS passes, handler order rotated per pass): NVSHMEM {3.4.5: ~/h2bin/ibgda_bench_int345k, 3.7.2:
# ~/bigbin2/ibgda_bench_int372s} x NIC_HANDLER {gpu, cpu, cpu_host_memory} x cells
#   aq   activeqp, 16 CTAs x 256 threads, A=256 active QPs to 1 peer, pool 256, warp posting, burst 1 (K4 kernel)
#   mr   stock msgrate, RC=16, 16 CTAs x 256 threads, 8 B
#   pl   put_lat 8 B, 2000 iters (bounded: a hang is recorded, not retried)
# Engagement evidence per cell: the handler line in the log (NVSHMEM_DEBUG=INFO), a CPU thread of the bench burning
# ~1 s/s of task-clock (cpu_sampler.sh, cycles:u per thread), NIC port counters, and the rate/latency itself.
set -uo pipefail
E=$(cd "$(dirname "$0")/../../.." && pwd); cd "$E"
JOBID=${JOBID:?}; INIT=${INIT:-kolyoz59}; TGT=${TGT:-kolyoz58}; REPS=${REPS:-3}; NIC=${NIC:-mlx5_0}
OUT=${OUT:-$E/results/validation/pib/20260915T203000Z-pibB/H2-handler}; mkdir -p "$OUT/raw"
CSV=$OUT/cells.csv; [[ -s $CSV ]] || echo "cell,rep,ver,handler,kind,rc,secs,handler_log,rows,pe0_value,unit,xmit_pkts_init,xmit_pkts_tgt,raw" > "$CSV"
printf '%s\n%s\n' "$INIT" "$TGT" > "$OUT/hostfile"; export SLURM_HOSTFILE=$OUT/hostfile
SRUN="srun --jobid=$JOBID --mpi=pmix -m arbitrary -N2 -n2 --ntasks-per-node=1 --gpus-per-task=1 --overlap --export=ALL"
declare -A BINV=( [345]=$HOME/h2bin/ibgda_bench_int345k [372]=$HOME/bigbin2/ibgda_bench_int372s )
declare -A ENVV=( [345]=env/nvshmem345_env.sh [372]=env/nvshmem372_env.sh )
{ echo "== H2 preflight $(date -u +%FT%TZ) job=$JOBID init=$INIT tgt=$TGT reps=$REPS"
  md5sum "${BINV[345]}" "${BINV[372]}" "$0" scripts/validation/pibB/cpu_sampler.sh
  for v in 345 372; do ( source "${ENVV[$v]}"; echo "-- $v NVSHMEM_HOME=$NVSHMEM_HOME"; ldd "${BINV[$v]}" | grep -E 'nvshmem|mpi' ); done
  ls -la /dev/gdrdrv 2>&1; } > "$OUT/versions.txt" 2>&1
pk() { for h in $INIT $TGT; do srun --jobid=$JOBID -w $h -N1 -n1 --overlap cat /sys/class/infiniband/$NIC/ports/1/counters/port_xmit_packets </dev/null 2>/dev/null; done | tr '\n' ' '; }
for h in $INIT $TGT; do
  srun --jobid=$JOBID -w $h -N1 -n1 --overlap --export=ALL taskset -c 56-63 bash scripts/validation/pibB/cpu_sampler.sh 'ibgda_bench' 2 \
    </dev/null >> "$OUT/cpu_telemetry_$h.txt" 2>&1 &
  SP="${SP:-} $!"
done
trap 'kill $SP 2>/dev/null' EXIT
CELL=0
cell() {  # cell <rep> <ver> <handler> <kind> <timeout> <env...> -- <args...>
  local rep=$1 ver=$2 hd=$3 kind=$4 to=$5; shift 5; local envs=(); while [[ $1 != -- ]]; do envs+=("$1"); shift; done; shift
  CELL=$((CELL+1)); local raw="$OUT/raw/c${CELL}_r${rep}_${ver}_${hd}_${kind}.log"
  echo "== c$CELL r$rep $ver $hd $kind $(date -u +%T)" >&2
  local p0; p0=($(pk)); local t0=$SECONDS
  ( source "${ENVV[$ver]}"; export NVSHMEM_HCA_LIST=$NIC:1 NVSHMEM_DISABLE_P2P=1 NVSHMEM_IBGDA_NIC_HANDLER=$hd NVSHMEM_DEBUG=INFO "${envs[@]}"
    echo "### t_start=$(date -u +%s) env: ${envs[*]} handler=$hd cmd: ${BINV[$ver]} $*"
    timeout "$to" $SRUN "${BINV[$ver]}" "$@" </dev/null ) > "$raw" 2>&1
  local rc=$? secs=$((SECONDS-t0)); local p1; p1=($(pk))
  local hl; hl=$(grep -m1 -oE 'NIC handler will be [A-Za-z_ ]+' "$raw" | sed 's/NIC handler will be //; s/ /_/g')
  local rows; rows=$(grep -cE '^(msgrate|activeqp|put_lat),' "$raw")
  local val unit; case $kind in
    pl) val=$(grep -E '^put_lat,' "$raw" | awk -F, '$14==0{print $12; exit}'); unit=p50_ns ;;
    *)  val=$(grep -E '^(msgrate|activeqp),' "$raw" | awk -F, '$14==0{print $10; exit}'); unit=mmps ;; esac
  echo "$CELL,$rep,$ver,$hd,$kind,$rc,$secs,${hl:-none},$rows,${val:-na},$unit,$(( ${p1[0]:-0} - ${p0[0]:-0} )),$(( ${p1[1]:-0} - ${p0[1]:-0} )),$(basename $raw)" >> "$CSV"
  echo "   rc=$rc ${secs}s handler=${hl:-none} value=${val:-na} $unit" >&2
}
HS=(gpu cpu cpu_host_memory)
for rep in $(seq 1 "$REPS"); do
  for v in 345 372; do
    for k in 0 1 2; do
      hd=${HS[(k + rep - 1) % 3]}
      cell $rep $v $hd aq 300 NVSHMEM_IBGDA_NUM_RC_PER_PE=256 NVSHMEM_IBGDA_RC_MAP_BY=cta -- \
        --mode activeqp --bytes 8 --iters 8000 --active-qps 256 --active-peers 1 --aq-drivers 1 --qp-burst 1 --qp-warp 1 --boost-ms 200 --ctas 16 --threads 256
      cell $rep $v $hd mr 300 NVSHMEM_IBGDA_NUM_RC_PER_PE=16 -- --mode msgrate --bytes 8 --iters 4000 --warmup 400 --ctas 16 --threads 256 --boost-ms 200
      cell $rep $v $hd pl 180 NVSHMEM_IBGDA_NUM_RC_PER_PE=2 -- --mode put_lat --bytes 8 --iters 2000 --boost-ms 200
    done
  done
done
gzip -f "$OUT"/raw/*.log
echo "== H2 preflight done $(date -u +%FT%TZ)" >&2
