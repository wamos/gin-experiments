# NVSHMEM 3.7.2 rebuilt with -DNVSHMEM_IBGDA_SUPPORT_GPUMEM_ONLY=ON
# (build-gpumem, 2026-09-01) — WQ/CQ/DBR buffers in GPU memory so the device
# path can use GPU-scope ordering. Same knobs as nvshmem372_env.sh otherwise.
# Bench: Experiments/ibgda_bench_372g.
export NVSHMEM_HOME=$HOME/Code/nvshmem-3.7.2/build-gpumem
export LD_LIBRARY_PATH=$NVSHMEM_HOME/src/lib:$LD_LIBRARY_PATH
export NVSHMEM_BOOTSTRAP=MPI
export NVSHMEM_REMOTE_TRANSPORT=ibgda
export NVSHMEM_IB_ENABLE_IBGDA=1
export NVSHMEM_IBGDA_NIC_HANDLER=gpu
export NVSHMEM_SYMMETRIC_SIZE=4g
export NVSHMEM_IB_ENABLE_RELAXED_ORDERING=1
export NVSHMEM_DISABLE_NVLS=1
