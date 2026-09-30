#!/usr/bin/env bash
#SBATCH --job-name=k4_fanout
#SBATCH --account=<account>
#SBATCH --qos=acc_ehpc
#SBATCH --partition=acc
#SBATCH --nodes=8
#SBATCH --ntasks-per-node=4
#SBATCH --cpus-per-task=20
#SBATCH --gpus-per-node=4
#SBATCH --time=01:00:00
#SBATCH --exclude=as07r3b[01-32],as07r4b[01-32],as07r5b[01-32]
#SBATCH --output=%x_%j.out
# K4: fan-out / fan-in at fixed sender-side active set,
# 8 full nodes, one GPU + NIC used per node (8 PEs), preflight first.
cd "$SLURM_SUBMIT_DIR"
STAMP=${STAMP:-k4_$SLURM_JOB_ID} BIN=${BIN:-$PWD/Experiments/ibgda_bench_mn5k4b} scripts/knee/run_k4_mn5.sh
