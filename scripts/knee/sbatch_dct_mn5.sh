#!/usr/bin/env bash
#SBATCH --job-name=knee_dct
#SBATCH --account=<account>
#SBATCH --qos=acc_ehpc
#SBATCH --partition=acc
#SBATCH --nodes=8
#SBATCH --ntasks-per-node=4
#SBATCH --cpus-per-task=20
#SBATCH --gpus-per-node=4
#SBATCH --time=00:50:00
#SBATCH --exclude=as07r3b[01-32],as07r4b[01-32],as07r5b[01-32]
#SBATCH --output=%x_%j.out
# K5 (MN5 part): NUM_DCT sweep at the DC knee, 8 nodes x
# 4 GPUs = 32 PEs, the rcsweep_45383707 geometry. Preflight aborts in ~1 min
# if the node set has a slow path.
cd "$SLURM_SUBMIT_DIR"
STAMP=${STAMP:-dct_$SLURM_JOB_ID} NPES=32 SCHED=dctsweep scripts/knee/run_knee_mn5.sh
