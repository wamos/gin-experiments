# P-RoCE single-node campaign (fal-b200-b, 2026-09-16): pristine NVSHMEM 3.7.2
# and NCCL 2.31.2 from the released CUDA 13 wheels (as on P-GB200), CUDA 13.2
# toolkit, OpenMPI 5.0.10rc2. Both PEs on this node, one GPU + one NIC each
# (env/proce_rank_wrap.sh), so P2P/NVLink and SHM must be disabled or the
# stacks never touch the NIC.
PROCE_LIBS=${PROCE_LIBS:-$HOME/tools/libs/lib/python3.10/site-packages/nvidia}
export MPI_HOME=/usr/mpi/gcc/openmpi-5.0.10rc2.2605121430
export NVSHMEM_HOME=$PROCE_LIBS/nvshmem
export LD_LIBRARY_PATH=$PROCE_LIBS/nvshmem/lib:$PROCE_LIBS/nccl/lib:$MPI_HOME/lib:/usr/local/cuda/lib64${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}

export NVSHMEM_BOOTSTRAP=MPI
export NVSHMEM_BOOTSTRAP_MPI_PLUGIN=$PROCE_LIBS/nvshmem/lib/nvshmem_bootstrap_mpi.so.3
export NVSHMEM_REMOTE_TRANSPORT=ibgda
export NVSHMEM_IB_ENABLE_IBGDA=1
export NVSHMEM_IBGDA_NIC_HANDLER=gpu
export NVSHMEM_SYMMETRIC_SIZE=4g
export NVSHMEM_IB_ENABLE_RELAXED_ORDERING=1
export NVSHMEM_DISABLE_NVLS=1
export NVSHMEM_DISABLE_MNNVL=1
export NVSHMEM_DISABLE_P2P=1
export NVSHMEM_IB_GID_INDEX=3          # RoCE v2, IPv4-mapped (show_gids)

export NCCL_NET=IB
export NCCL_IB_GID_INDEX=3
export NCCL_P2P_DISABLE=1
export NCCL_SHM_DISABLE=1
export NCCL_NVLS_ENABLE=0
export NCCL_MNNVL_ENABLE=0
export NCCL_GIN_ENABLE=1
export NCCL_SOCKET_IFNAME=${NCCL_SOCKET_IFNAME:-lo}
export OMPI_MCA_coll_hcoll_enable=0
