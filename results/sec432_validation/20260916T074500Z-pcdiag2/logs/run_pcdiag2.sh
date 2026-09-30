#!/usr/bin/env bash
# R1 step 1: smallest possible producer/consumer repro of the NVSHMEM -rdc hang.
# usage: BIN=seam2_372r_lean_O3 TAG=t1 EXTRA="" TMO=150 ./run_pcdiag2.sh "<seam args>"
set -uo pipefail
E=/home/user/Code/Dissecting-IBGDA/Dissecting-IBGDA-Experiments
S=$E/results/sec432_validation/20260916T074500Z-pcdiag2
JOBID=${JOBID:-1561452}; BIN=${BIN:-seam2_372r_lean_O3}; TAG=${TAG:?}; TMO=${TMO:-150}
export SLURM_HOSTFILE=$S/hostfile
source $E/env/nvshmem372_env.sh
export NVSHMEM_IBGDA_NUM_RC_PER_PE=${RC:-16}
SRUN="srun --jobid=$JOBID --mpi=pmix -m arbitrary -N2 -n2 --ntasks-per-node=1 --gpus-per-task=1 --overlap --export=ALL"
echo "### $(date -u +%FT%TZ) TAG=$TAG BIN=$BIN RC=$NVSHMEM_IBGDA_NUM_RC_PER_PE TMO=$TMO args='$*'" | tee -a $S/logs/pcdiag2.log
timeout $TMO $SRUN stdbuf -oL -eL $E/Experiments/sec432/bin/$BIN --mode seam "$@" \
  > $S/raw/$TAG.csv 2> $S/raw/$TAG.err </dev/null
rc=$?
echo "### rc=$rc rows=$(grep -c '^pc,' $S/raw/$TAG.csv 2>/dev/null) hdr=$(grep -c '^pc,impl' $S/raw/$TAG.csv 2>/dev/null)" | tee -a $S/logs/pcdiag2.log
exit $rc
