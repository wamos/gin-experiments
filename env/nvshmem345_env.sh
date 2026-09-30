# NVSHMEM 3.4.5 (stable release) on kolyoz H200 + CX-7.
# Built from the local v3.4.5-0 tag into a tree separate from the 3.8.0-dev checkout.
export NVSHMEM_HOME=$HOME/Code/nvshmem-3.4.5/build
export LD_LIBRARY_PATH=$NVSHMEM_HOME/src/lib:$LD_LIBRARY_PATH
export NVSHMEM_BOOTSTRAP=MPI
export NVSHMEM_REMOTE_TRANSPORT=ibgda
export NVSHMEM_IB_ENABLE_IBGDA=1
export NVSHMEM_IBGDA_NIC_HANDLER=gpu
export NVSHMEM_SYMMETRIC_SIZE=4g
export NVSHMEM_IB_ENABLE_RELAXED_ORDERING=1
export NVSHMEM_DISABLE_NVLS=1
