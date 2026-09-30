# NVSHMEM 3.7.2 (v3.7.2-0 tag, built 2026-08-31) on kolyoz H200 + CX-7.
# Same knobs as nvshmem345_env.sh; only the build tree differs. Matches the
# P-RoCE library version, removing the cross-platform version confound.
export NVSHMEM_HOME=$HOME/Code/nvshmem-3.7.2/build
export LD_LIBRARY_PATH=$NVSHMEM_HOME/src/lib:$LD_LIBRARY_PATH
export NVSHMEM_BOOTSTRAP=MPI
export NVSHMEM_REMOTE_TRANSPORT=ibgda
export NVSHMEM_IB_ENABLE_IBGDA=1
export NVSHMEM_IBGDA_NIC_HANDLER=gpu
export NVSHMEM_SYMMETRIC_SIZE=4g
export NVSHMEM_IB_ENABLE_RELAXED_ORDERING=1
export NVSHMEM_DISABLE_NVLS=1
