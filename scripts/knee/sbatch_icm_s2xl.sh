#!/usr/bin/env bash
#SBATCH --job-name=icm_s2xl
#SBATCH --account=<account>
#SBATCH --qos=acc_ehpc
#SBATCH --partition=acc
#SBATCH --nodes=256
#SBATCH --ntasks-per-node=4
#SBATCH --cpus-per-task=20
#SBATCH --gpus-per-node=4
#SBATCH --time=15:00:00
#SBATCH --output=%x_%j.out
# Axis ICM stage 2 XL (A2 at 1024 GPUs/NICs). No outbound network
# needed. Stamp carries the job id so a re-run can never overwrite this run.
cd "$SLURM_SUBMIT_DIR"
STAMP=${STAMP:-mn5s2xl_$SLURM_JOB_ID} scripts/knee/run_icm_mn5_stage2xl.sh
