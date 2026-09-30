#!/usr/bin/env bash
#SBATCH --job-name=k4gin_proxy
#SBATCH --account=<account>
#SBATCH --qos=acc_debug
#SBATCH --partition=acc
#SBATCH --nodes=8
#SBATCH --ntasks-per-node=4
#SBATCH --cpus-per-task=20
#SBATCH --gpus-per-node=4
#SBATCH --time=01:30:00
#SBATCH --exclude=as07r3b[01-32],as07r4b[01-32],as07r5b[01-32]
#SBATCH --output=%x_%j.out
# K4 geometry through NCCL 2.31 GIN proxy (type 2).
cd "$SLURM_SUBMIT_DIR"
STAMP=${STAMP:-k4gin_$SLURM_JOB_ID} scripts/knee/run_k4gin_mn5.sh
