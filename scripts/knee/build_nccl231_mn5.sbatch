#!/usr/bin/env bash
#SBATCH --job-name=nccl231_build
#SBATCH --account=<account>
#SBATCH --qos=acc_debug
#SBATCH --partition=acc
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=4
#SBATCH --cpus-per-task=20
#SBATCH --gpus-per-node=4
#SBATCH --time=01:30:00
#SBATCH --output=%x_%j.out
# Build NCCL 2.31.2 (GIN device API + GIN IB proxy) on an MN5 compute node,
# CUDA 13.2, sm_90 only. Source cloned on the login node beforehand.
set -x
export CUDA_HOME=${CUDA_HOME:-/apps/ACC/CUDA/13.2}
export PATH=$CUDA_HOME/bin:$PATH
NCCL_SRC=${NCCL_SRC:-$HOME/Code/nccl-2.31.2}
cd "$NCCL_SRC" || exit 1
nvcc --version | tail -1; gcc --version | head -1
make -j72 src.build NVCC_GENCODE="-gencode=arch=compute_90,code=sm_90" CUDA_HOME=$CUDA_HOME 2>&1 | tail -n 40
ls -la build/lib/libnccl.so* build/include/nccl_device 2>&1 | head
