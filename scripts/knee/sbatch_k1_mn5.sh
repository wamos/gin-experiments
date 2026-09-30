#!/usr/bin/env bash
#SBATCH --job-name=k1_activeqp
#SBATCH --account=<account>
#SBATCH --qos=acc_debug
#SBATCH --partition=acc
#SBATCH --nodes=2
#SBATCH --ntasks-per-node=4
#SBATCH --cpus-per-task=20
#SBATCH --gpus-per-node=4
#SBATCH --time=01:55:00
#SBATCH --exclude=as07r3b[01-32],as07r4b[01-32],as07r5b[01-32]
#SBATCH --output=%x_%j.out
# K1 wrapper: two full nodes (one GPU/NIC used per node,
# full nodes so no other job shares the host bridge), node preflight first.
cd "$SLURM_SUBMIT_DIR"
STAMP=${STAMP:-k1${WARP:+w}_$SLURM_JOB_ID} scripts/knee/run_k1_mn5.sh
