# NVSHMEM 3.4.5 (v3.4.5-0 source build) on MareNostrum 5 acc: H100-SXM + CX-7.
# Built with NVSHMEM_MPI_SUPPORT=OFF -- bootstrap is PMI2 (`srun --mpi=pmi2`),
# and benchmarks must be built with -DBENCH_NO_MPI.
#
# Full IBGDA (NIC_HANDLER=gpu) does NOT work here: the open kernel module has
# no PeerMappingOverride, cudaHostRegister(IoMemory) on the NIC UAR returns
# cudaErrorNotPermitted, and NVSHMEM silently falls back to the CPU handler at
# exit code 0. The valid modes are IBRC and CPU-assisted IBGDA. Every run must
# grep its NVSHMEM_DEBUG=INFO log for "NIC handler will be" and record it.
export NVSHMEM_HOME=$HOME/Code/nvshmem-install
# Must not depend on the sbatch submitter's shell: the binary needs
# libcudart.so.12 from cuda/12.6, and set -u callers abort on an unset
# LD_LIBRARY_PATH (jobs 44392098/44392099 died this way).
export LD_LIBRARY_PATH=$NVSHMEM_HOME/lib:/apps/ACC/CUDA/12.6/lib64${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}
export NVSHMEM_IB_ENABLE_IBGDA=1
export NVSHMEM_IBGDA_NIC_HANDLER=cpu
export NVSHMEM_SYMMETRIC_SIZE=4g
export NVSHMEM_IB_ENABLE_RELAXED_ORDERING=1
export NVSHMEM_DISABLE_NVLS=1
export NVSHMEM_DEBUG=INFO
