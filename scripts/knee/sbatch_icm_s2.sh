#!/usr/bin/env bash
#SBATCH --job-name=icm_s2
#SBATCH --account=<account>
#SBATCH --qos=acc_ehpc
#SBATCH --partition=acc
#SBATCH --nodes=16
#SBATCH --ntasks-per-node=4
#SBATCH --cpus-per-task=20
#SBATCH --gpus-per-node=4
#SBATCH --time=04:00:00
#SBATCH --output=%x_%j.out
# Axis ICM stage 2 (A2) batch wrapper. No outbound network needed.
cd "$SLURM_SUBMIT_DIR"
STAMP=${STAMP:-mn5s2_$SLURM_JOB_ID} scripts/knee/run_icm_mn5_stage2.sh
