#!/usr/bin/env bash
# One launch of the DeepEP runtime harness (ll_runtime.py) on a node pair.
#
#   JOBID=<job> VARIANT=A|I MODE=nvl|rdma REP=<k> [NODES=kolyoz58,kolyoz59] [TOKENS=128] \
#   [STAMPDIR=results/deepep_runtime/<stamp>] [ARGS="--modes ..."] ./run_rt.sh
#
# VARIANT A imports the production extension (installed editable in $VENV);
# VARIANT I puts the instrumented clone ($RT, see build_rt.sh) first on PYTHONPATH. Every rank records
# the extension path and md5 it actually loaded. MODE rdma passes --disable-nvlink
# (NVSHMEM_DISABLE_P2P=1); same-rank destinations stay local copies in both modes.
# Output: $STAMPDIR/raw/runs/<nodeA>_<nodeB>/<VARIANT>_<MODE>_t<TOKENS>/r<REP>/{cmd.txt,run.log,pre.txt,post.txt,rank*.json,rank*.npz}
set -u
HERE=$(cd "$(dirname "$0")" && pwd)
ROOT=$(cd "$HERE/../.." && pwd)
JOBID=${JOBID:?}
VARIANT=${VARIANT:?A|I}
MODE=${MODE:?nvl|rdma}
REP=${REP:?}
NODES=${NODES:-kolyoz58,kolyoz59}
TOKENS=${TOKENS:-128}
STAMPDIR=${STAMPDIR:-$ROOT/results/deepep_runtime/$(cat "$ROOT/results/deepep_runtime/.current_stamp")}
ARGS=${ARGS:-}
VENV=${VENV:-$HOME/Code/deepep-venv}
RT=${RT:-$HOME/Code/DeepEP-rt}
CUDA_HOME=${CUDA_HOME:-/usr/local/cuda}
HCAS="mlx5_0 mlx5_1 mlx5_4 mlx5_5"
case $VARIANT in
  A) PYP="" ;;
  I) PYP=$RT ;;
  *) echo "bad VARIANT"; exit 2 ;;
esac
EXTRA=""
[[ $MODE == rdma ]] && EXTRA="--disable-nvlink"
OUT=$STAMPDIR/raw/runs/${NODES//,/_}/${VARIANT}_${MODE}_t${TOKENS}/r${REP}
mkdir -p "$OUT"
MASTER=${NODES%%,*}
PORT=${MASTER_PORT:-$((29600 + (RANDOM % 400)))}

snap() {  # snap <file>
  for n in ${NODES//,/ }; do
    srun --jobid=$JOBID -w $n -N1 -n1 --overlap --export=ALL bash -c "
      echo \"== $n \$(date -u +%FT%T.%N)\"
      for h in $HCAS; do d=/sys/class/infiniband/\$h/ports/1/counters;
        echo \"$n \$h \$(cat \$d/port_xmit_data) \$(cat \$d/port_rcv_data) \$(cat \$d/port_xmit_packets) \$(cat \$d/port_rcv_packets)\"; done
      nvidia-smi --query-gpu=index,pci.bus_id,clocks.sm,utilization.gpu,memory.used,temperature.gpu --format=csv,noheader | sed \"s/^/$n gpu /\"
      nvidia-smi --query-compute-apps=pid,process_name,used_memory --format=csv,noheader | sed \"s/^/$n apps /\"
      chronyc tracking 2>/dev/null | grep -E 'System time|Leap' | sed \"s/^/$n chrony /\"
      echo \"$n load \$(cat /proc/loadavg)\"" </dev/null
  done > "$1" 2>&1
}

CMD="python $HERE/ll_runtime.py --num-processes 4 --num-tokens $TOKENS --hidden 7168 --num-topk 8 --num-experts 288 $EXTRA --routes $STAMPDIR/raw/routes --out $OUT --sample-offset $REP $ARGS"
{
  echo "date $(date -u +%FT%TZ) jobid $JOBID nodes $NODES variant $VARIANT mode $MODE tokens $TOKENS rep $REP port $PORT"
  echo "PYTHONPATH=$PYP"
  echo "$CMD"
} > "$OUT/cmd.txt"
snap "$OUT/pre.txt"
t0=$(date +%s)
srun --jobid=$JOBID -w $NODES --nodes=2 --ntasks-per-node=1 --gpus-per-node=4 \
     --cpus-per-task=64 --export=ALL --kill-on-bad-exit=1 --overlap bash -c "
  # node rank = position of this host in NODES (SLURM_NODEID follows allocation order, so a swapped NODES list would
  # put rank 0 on the wrong node while MASTER_ADDR points at the first listed node -> rendezvous timeout)
  h=\$(hostname -s); i=0; RANK=; for n in ${NODES//,/ }; do [ \"\$n\" = \"\$h\" ] && RANK=\$i; i=\$((i+1)); done
  [ -n \"\$RANK\" ] || { echo \"host \$h not in NODES=$NODES\"; exit 2; }
  export RANK WORLD_SIZE=2 MASTER_ADDR=$MASTER MASTER_PORT=$PORT
  export CUDA_HOME=$CUDA_HOME
  export NCCL_IB_HCA=mlx5_0,mlx5_1,mlx5_4,mlx5_5 EP_NIC_NAME=mlx5_0
  export PYTHONPATH=$PYP
  source $VENV/bin/activate; cd $OUT
  exec $CMD" </dev/null > "$OUT/run.log" 2>&1
rc=$?
snap "$OUT/post.txt"
echo "rc $rc elapsed_s $(( $(date +%s) - t0 ))" >> "$OUT/cmd.txt"
echo "   $(date -u +%T) ${VARIANT}_${MODE}_t${TOKENS} r$REP rc=$rc $(grep -c 'valid=True' "$OUT/run.log")/8 valid, $(( $(date +%s) - t0 )) s"
exit $rc
