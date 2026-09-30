#!/usr/bin/env bash
#SBATCH --job-name=k2a2a_host
#SBATCH --account=<account>
#SBATCH --qos=acc_ehpc
#SBATCH --partition=acc
#SBATCH --nodes=8
#SBATCH --ntasks-per-node=4
#SBATCH --cpus-per-task=20
#SBATCH --gpus-per-node=4
#SBATCH --time=00:45:00
#SBATCH --exclude=as07r3b[01-32],as07r4b[01-32],as07r5b[01-32]
#SBATCH --output=%x_%j.out
# Host-verbs all-to-all twin of K4 (no GPU, no NVSHMEM).
cd "$SLURM_SUBMIT_DIR"
STAMP=${STAMP:-k2a2a_$SLURM_JOB_ID} scripts/knee/run_k2a2a_mn5.sh
