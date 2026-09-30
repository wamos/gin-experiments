#!/usr/bin/env bash
#SBATCH --job-name=k51_dcswitch
#SBATCH --account=<account>
#SBATCH --qos=acc_debug
#SBATCH --partition=acc
#SBATCH --nodes=4
#SBATCH --ntasks-per-node=4
#SBATCH --cpus-per-task=20
#SBATCH --gpus-per-node=4
#SBATCH --time=01:30:00
#SBATCH --exclude=as07r3b[01-32],as07r4b[01-32],as07r5b[01-32]
#SBATCH --output=%x_%j.out
# K5.1 on MN5: DC per-WQE destination switching, matched cells.
cd "$SLURM_SUBMIT_DIR"
STAMP=${STAMP:-k51_$SLURM_JOB_ID} scripts/knee/run_k51_mn5.sh
