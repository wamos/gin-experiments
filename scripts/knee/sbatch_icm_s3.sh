#!/usr/bin/env bash
#SBATCH --job-name=icm_s3
#SBATCH --account=<account>
#SBATCH --qos=acc_ehpc
#SBATCH --partition=acc
#SBATCH --nodes=32
#SBATCH --ntasks-per-node=4
#SBATCH --cpus-per-task=20
#SBATCH --gpus-per-node=4
#SBATCH --time=04:00:00
#SBATCH --output=%x_%j.out
# Axis ICM stage 3 (A2 knee localization) batch wrapper.
# 32 nodes x 4 GPUs = npes 128. ~96 cells at ~45 s each ~= 75 min; the 4 h
# limit is retry headroom, not the expected runtime. No outbound network.
cd "$SLURM_SUBMIT_DIR"
STAMP=${STAMP:-mn5s3_$SLURM_JOB_ID} scripts/knee/run_icm_mn5_stage3.sh
