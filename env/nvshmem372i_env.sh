# NVSHMEM 3.7.2 rebuilt with -DNVSHMEM_ENABLE_ALL_DEVICE_INLINING=ON
# (build-inline, 2026-09-01) for the resident-cost experiment: the device
# library is header-inlined into the caller instead of an -rdc ABI call into
# TUs compiled at --maxrregcount=32. Same knobs as nvshmem372_env.sh.
# Bench: Experiments/regcost_372i, regprim_372i.
export NVSHMEM_HOME=$HOME/Code/nvshmem-3.7.2/build-inline
export LD_LIBRARY_PATH=$NVSHMEM_HOME/src/lib:$LD_LIBRARY_PATH
export NVSHMEM_BOOTSTRAP=MPI
export NVSHMEM_REMOTE_TRANSPORT=ibgda
export NVSHMEM_IB_ENABLE_IBGDA=1
export NVSHMEM_IBGDA_NIC_HANDLER=gpu
export NVSHMEM_SYMMETRIC_SIZE=4g
export NVSHMEM_IB_ENABLE_RELAXED_ORDERING=1
export NVSHMEM_DISABLE_NVLS=1
