#!/usr/bin/env bash
#SBATCH --job-name=k4big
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
# Push the active set. Stage 1, pool 4,096 per peer
# (32,768 QPs created per NIC): one sender over 1/2/7 peers to 28,672 active,
# every NIC sending and serving to 28,672 per direction, a receive-only NIC
# serving 2/4/7 senders x 4,096 = 8,192..28,672. Stage 2, pool 8,192 per peer
# (65,536 created per NIC): 32,768 over 4 peers and 57,344 into one NIC; it
# may fail to allocate, which is itself the answer.
cd "$SLURM_SUBMIT_DIR"
export BIN=$PWD/Experiments/ibgda_bench_mn5k4e CELL_TIMEOUT=900 ITERS=16000
STAMP=k4big_$SLURM_JOB_ID POOL=4096 SCHED="preflight pkt target" PKT_REPS=2 \
  PKT_CELLS="4096:1 8192:2 7168:7 14336:7 28672:7" \
  TARGET_A=4096 TARGET_D="2 4 7" TARGET_R=7 TARGET_REPS=2 scripts/knee/run_k4pkt_mn5.sh
STAMP=k4big2_$SLURM_JOB_ID POOL=8192 SCHED="pkt target" PKT_REPS=1 \
  PKT_CELLS="32768:4" TARGET_A=8192 TARGET_D="1 4 7" TARGET_R=7 TARGET_REPS=1 scripts/knee/run_k4pkt_mn5.sh
