# NVSHMEM 3.7.2 rebuilt with -DNVSHMEM_BUILD_P2P_ONLY=ON (build-p2p,
# 2026-09-01): all remote transports removed -- the control for the
# resident-cost experiment ("reduce device register pressure" is the option's
# stated purpose). Shares the header-inline code path with the inlined build
# (src/device/CMakeLists.txt:198). Static capture only; it cannot put over IB
# by construction. Bench: Experiments/regcost_372p, regprim_372p.
export NVSHMEM_HOME=$HOME/Code/nvshmem-3.7.2/build-p2p
export LD_LIBRARY_PATH=$NVSHMEM_HOME/src/lib:$LD_LIBRARY_PATH
export NVSHMEM_BOOTSTRAP=MPI
export NVSHMEM_SYMMETRIC_SIZE=4g
export NVSHMEM_DISABLE_NVLS=1
