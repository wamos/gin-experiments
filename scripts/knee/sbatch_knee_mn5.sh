#!/usr/bin/env bash
#SBATCH --job-name=knee_k13
#SBATCH --account=<account>
#SBATCH --qos=acc_ehpc
#SBATCH --partition=acc
#SBATCH --nodes=32
#SBATCH --ntasks-per-node=4
#SBATCH --cpus-per-task=20
#SBATCH --gpus-per-node=4
#SBATCH --time=04:00:00
#SBATCH --exclude=as07r3b[01-32],as07r4b[01-32],as07r5b[01-32]
#SBATCH --output=%x_%j.out
# K1 (hostmem rings) + K3 (DC) + K4a (ring depth) batch wrapper.
# 32 nodes x 4 GPUs = npes 128, same geometry as stage 3 (job 44420710,
# ~50 s per cell). ~150 cells ~= 2 h 05; 4 h is headroom (hostmem setup is slower).
cd "$SLURM_SUBMIT_DIR"
STAMP=${STAMP:-knee_$SLURM_JOB_ID} scripts/knee/run_knee_mn5.sh
