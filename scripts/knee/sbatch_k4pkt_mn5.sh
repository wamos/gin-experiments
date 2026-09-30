#!/usr/bin/env bash
#SBATCH --job-name=k4pktpay
#SBATCH --account=<account>
#SBATCH --qos=acc_debug
#SBATCH --partition=acc
#SBATCH --nodes=8
#SBATCH --ntasks-per-node=4
#SBATCH --cpus-per-task=20
#SBATCH --gpus-per-node=4
#SBATCH --time=02:00:00
#SBATCH --exclude=as07r3b[01-32],as07r4b[01-32],as07r5b[01-32]
#SBATCH --output=%x_%j.out
# Packet counters, payload sweep, burst and receive-only
# target cells on the K4 geometry (8 full nodes, one GPU + NIC per node).
# acc_debug: one job per user, starts within minutes, 2 h cap.
cd "$SLURM_SUBMIT_DIR"
STAMP=${STAMP:-k4pktpay_$SLURM_JOB_ID} BIN=${BIN:-$PWD/Experiments/ibgda_bench_mn5k4c} scripts/knee/run_k4pkt_mn5.sh
