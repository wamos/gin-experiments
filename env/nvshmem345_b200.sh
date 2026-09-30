# NVSHMEM 3.4.5 on the GCP A4 B200 node: 8x B200 (sm_100) + 8x CX-7 @400 Gb/s
# RoCE v2, one NIC per GPU, single node.
#
# Built from $HOME/Code/nvshmem-3.4.5 @ v3.4.5-0 with:
#   -DCMAKE_CUDA_ARCHITECTURES="100-real" -DNVSHMEM_IBGDA_SUPPORT=ON
#   -DNVSHMEM_IBRC_SUPPORT=ON -DNVSHMEM_IBDEVX_SUPPORT=ON -DNVSHMEM_USE_MLX5DV=ON
#   -DNVSHMEM_USE_GDRCOPY=OFF   (gdrcopy is absent here, and NIC_HANDLER=cpu was
#                                inert on kolyoz anyway)
#
# Four differences from env/nvshmem345_env.sh, all forced by the platform:
#   1. local build tree, sm_100 rather than sm_90
#   2. NVSHMEM_IB_GID_INDEX=3 -- RoCE v2 with the IPv4-mapped GID. kolyoz was
#      InfiniBand and needed no GID at all. Verified against show_gids: index 3
#      is the v2/IPv4 entry on every one of mlx5_0..7.
#   3. NVSHMEM_DISABLE_P2P=1 -- both PEs are on one node here. With P2P enabled
#      (the default) an intra-node put is GPU stores over NVLink and the remote
#      transport is never exercised at all, whatever REMOTE_TRANSPORT says. This
#      is not an attempt to emulate a second node; it is the only way device-side
#      RDMA happens on one box. Left overridable because the NVLink-vs-forced-NIC
#      comparison is itself an experiment (axis B9).
#   4. LAUNCH_TPL instead of srun -- there is no SLURM on this node. See
#      env/b200_launch.sh for why the rank->NUMA mapping is what it is.
export NVSHMEM_HOME=$HOME/Code/nvshmem-3.4.5/build
export MPI_HOME=/usr/mpi/gcc/openmpi-5.0.10rc2.2605121430
# :- defaults because the run_*.sh drivers source this under `set -u`.
export PATH=$MPI_HOME/bin:${PATH:-/usr/bin:/bin}
export LD_LIBRARY_PATH=$NVSHMEM_HOME/src/lib:$MPI_HOME/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}

export NVSHMEM_BOOTSTRAP=MPI
export NVSHMEM_REMOTE_TRANSPORT=ibgda
export NVSHMEM_IB_ENABLE_IBGDA=1
export NVSHMEM_IBGDA_NIC_HANDLER=gpu
export NVSHMEM_SYMMETRIC_SIZE=4g
export NVSHMEM_IB_ENABLE_RELAXED_ORDERING=1
export NVSHMEM_DISABLE_NVLS=1

export NVSHMEM_IB_GID_INDEX=${NVSHMEM_IB_GID_INDEX:-3}

# NVSHMEM_DISABLE_P2P is deliberately NOT set for the two-node configuration.
# Point 3 above applied while there was only one machine. With --map-by node the
# suite's peer = mype+1 always lands on the *other* host, so the remote transport
# is exercised without forcing anything, and leaving P2P at its default keeps the
# stack in its realistic configuration. It stays a swept variable for axis B9.
export LAUNCH_TPL=${LAUNCH_TPL:-"$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/b200_launch_mn.sh %NP"}

# Why a second build exists alongside 3.7.2:
# 3.7.2 hangs inside nvshmem_init with >1 PE per node (all ranks reach
# "NVLS: disabled by user" and stop; reproduced at np=4 on two nodes, killed by
# timeout at 96 s, while np=2 completes in 14 s). That is the same defect
# seen earlier on 3.8.0-dev. The multi-NIC axes (9, 9t)
# need >1 PE per node by construction -- one PE per HCA -- so they cannot run on
# 3.7.2 at all. kolyoz ran 9/9t on 3.4.5 only, for exactly this reason.
# Use this env for those axes; everything else is reported from 3.7.2.
