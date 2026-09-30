#!/usr/bin/env bash
#SBATCH --job-name=k4thr
#SBATCH --account=<account>
#SBATCH --qos=acc_debug
#SBATCH --partition=acc
#SBATCH --nodes=8
#SBATCH --ntasks-per-node=4
#SBATCH --cpus-per-task=20
#SBATCH --gpus-per-node=4
#SBATCH --time=00:40:00
#SBATCH --exclude=as07r3b[01-32],as07r4b[01-32],as07r5b[01-32]
#SBATCH --output=%x_%j.out
# Large active set with PER-THREAD posting (WARP=0: every put is one WQE,
# one doorbell, and the thread moves to another QP after each put, so 4,096
# connections are in flight at any instant and 28,672 rotate): one sender
# over 1 / 7 peers, every NIC sending and serving, a receive-only NIC serving
# 7 x 4,096. Pool 4,096 per peer, 32,768 QPs created per NIC.
cd "$SLURM_SUBMIT_DIR"
export BIN=$PWD/Experiments/ibgda_bench_mn5k4e CELL_TIMEOUT=900 ITERS=8000 WARP=0
STAMP=k4thr_$SLURM_JOB_ID POOL=4096 SCHED="preflight pkt target" PKT_REPS=1 \
  PKT_CELLS="4096:1 28672:7" \
  TARGET_A=4096 TARGET_D="7" TARGET_R=7 TARGET_REPS=1 scripts/knee/run_k4pkt_mn5.sh
