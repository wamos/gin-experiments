#!/usr/bin/env bash
# Per-rank wrapper for the two-node B200 runs.
#
# Restricts each rank to GPUs 4-7 and binds it to the NUMA node those GPUs sit
# on. Two reasons for the GPU choice:
#   - GPU0 on node 2 (198.51.100.2) is in use by another job, and GPU1 there has a
#     resident context; the 4-7 quad avoids both.
#   - GPU4-7 + NIC4-7 are one PCIe-switch quad on NUMA1 on *both* nodes
#     (nvidia-smi topo -m: GPU4/5 PIX to NIC4/5, GPU6/7 PIX to NIC6/7), so every
#     PE is PIX to its NIC and local to its memory. GPU0-3/NIC0-3 is the mirror
#     quad on NUMA0.
#
# The benchmarks select their device as (MPI shared-comm local rank % ndev), so
# with CUDA_VISIBLE_DEVICES=4,5,6,7 local ranks 0..3 land on physical GPU4..7.
# Combined with mpirun --map-by node (round-robin over the two hosts) this pairs
# PE 2k on node 1 with PE 2k+1 on node 2 *on the same GPU index*, and therefore
# on the same RoCE rail: gpu4rdma0 is 198.51.100.11 on node 1 and 198.51.100.12 on
# node 2, gpu5rdma0 is 10.7.0.x, and so on. That matches the suite's "even PEs
# drive, odd PEs are targets, peer = mype+1" assumption.
#
# NUMA1 = cores 56-111,168-223 on both nodes (lscpu, verified on each). --map-by
# node leaves PRRTE without a sensible binding to infer, so bind explicitly here
# rather than via --bind-to.
#
# taskset rather than numactl: numactl is not installed on either node. Pinning
# the CPUs is what matters here anyway -- the pages these ranks care about are
# first-touched by the rank itself, so CPU affinity carries memory locality with
# it, and the large buffers live in GPU memory regardless.
set -u
HERE="$(cd "$(dirname "$0")" && pwd)"

# Expose exactly ONE GPU per rank, indexed by the launcher's local rank.
#
# The benchmarks pick their device as (MPI shared-comm local rank % ndev), where
# the local rank comes from MPI_Comm_split_type(MPI_COMM_TYPE_SHARED). That call
# is unreliable on this pair -- OpenMPI 5.0.10rc2 returns inconsistent group
# sizes across the two nodes (and MPI_ERR_TRUNCATE outright under the default
# han/tuned coll components, hence --mca coll basic,libnbc,self in the
# launcher). Handing each rank a single visible device makes ndev == 1, so
# (whatever % 1) == 0 and the device choice is correct no matter what
# split_type reports. OMPI_COMM_WORLD_LOCAL_RANK comes from PRRTE and *is*
# correct -- verified 0..3 per node.
_gpus=${B200_GPUS:-4,5,6,7}
IFS=',' read -ra _g <<< "$_gpus"
_lr=${OMPI_COMM_WORLD_LOCAL_RANK:-0}
export CUDA_VISIBLE_DEVICES=${_g[$(( _lr % ${#_g[@]} ))]}

# Give each node a distinct hostname *as seen by this rank only*. Both machines
# are really called "fal-b200", and NVSHMEM decides which PEs share a host by
# hashing gethostname() alone (nvshmem/src/host/util/util.cpp:40). Without this
# it treats PEs on the two different machines as node-local, never selects the
# remote transport, and reports message rates while moving zero bytes over the
# NICs. See env/hostshim/hostshim.c. Derived from the primary IP so the wrapper
# needs no per-node configuration: 198.51.100.1 -> fal-b200-58, .66 -> fal-b200-66.
# RETIRED 2026-08-02, kept for the record and as a fallback.
#
# The shim fixed NVSHMEM's own hostHash but NOT MPI/PMIx locality, which the
# runtime computes outside the application. With both machines really named
# fal-b200, PMIx merged them: at np=4 across two nodes MPI_COMM_TYPE_SHARED
# reported group sizes of 3 and 2 for what should be 2 and 2 -- inconsistent
# within a single communicator. That corrupted NVSHMEM's bootstrap collectives
# and hung team setup for any run with >1 PE per node, on 3.4.5 and 3.7.2 alike.
#
# The real fix was to give the machines distinct hostnames (fal-b200-a /
# fal-b200-b via hostnamectl), which repairs PMIx locality at the source and
# also cured the MPI_ERR_TRUNCATE that MPI_Comm_split_type used to throw under
# the default han/tuned collective components.
#
# Set B200_HOSTSHIM=1 to re-enable, e.g. on a pair whose names collide again and
# where renaming is not possible -- but note it only fixes 1-PE-per-node runs.
if [[ "${B200_HOSTSHIM:-0}" == "1" ]]; then
  if [[ -z "${NVSHMEM_HOST_NAME_OVERRIDE:-}" ]]; then
    _ip=$(hostname -I | awk '{print $1}')
    export NVSHMEM_HOST_NAME_OVERRIDE="fal-b200-${_ip##*.}"
  fi
  export LD_PRELOAD="$HERE/hostshim/hostshim.so${LD_PRELOAD:+:$LD_PRELOAD}"
fi

# Translate a NIC *index* list into this node's device names.
#
# The two machines name the same hardware differently: node 1 enumerates
# mlx5_0..7, node 2 rocep145s0/rocep146s0/rocep152s0/rocep153s0/rocep198s0/
# rocep199s0/rocep205s0/rocep206s0. NVSHMEM_HCA_LIST is a single environment
# variable shared by both, so a literal name list cannot be correct on both
# ends. Indices are stable across the pair: on each node the Nth device in
# ibv_devinfo -l order is gpuNrdma0, and the rails line up (index 4 is
# 198.51.100.11 on node 1 and 198.51.100.12 on node 2).
#
# So NVSHMEM_HCA_LIST=4,5,6,7 becomes mlx5_4,mlx5_5,mlx5_6,mlx5_7 here and
# rocep198s0,rocep199s0,rocep205s0,rocep206s0 there. A list containing letters
# is passed through untouched, so kolyoz-style name lists still work.
if [[ "${NVSHMEM_HCA_LIST:-}" =~ ^[0-9]+(,[0-9]+)*$ ]]; then
  # sed, not `tr -d '[:space:]'`: tr would strip the newlines too and collapse
  # the whole device list onto one line, leaving mapfile with a single element.
  mapfile -t _devs < <(ibv_devinfo -l | tail -n +2 | sed 's/[[:space:]]//g' | grep -v '^$')
  _out=""
  IFS=',' read -ra _idx <<< "$NVSHMEM_HCA_LIST"
  for i in "${_idx[@]}"; do
    [[ -n "${_devs[$i]:-}" ]] || { echo "b200_rank_wrap: no HCA at index $i on $(hostname) (have ${#_devs[@]})" >&2; exit 1; }
    _out+="${_out:+,}${_devs[$i]}"
  done
  export NVSHMEM_HCA_LIST="$_out"
fi

# CPU affinity. A single list pins every rank the same way (the usual case: all
# ranks on GPUs 4-7, all on NUMA1). A '|'-separated list is indexed by local
# rank instead, which is what axis B7's across-socket configuration needs --
# there ranks 0/1 sit on GPU2/3 (NUMA0) and ranks 2/3 on GPU4/5 (NUMA1), so one
# global CPU set would put half the ranks on the wrong socket and confound the
# very thing being measured.
_cpus=${B200_CPUS:-56-111,168-223}
if [[ "$_cpus" == *"|"* ]]; then
  IFS='|' read -ra _cl <<< "$_cpus"
  _cpus=${_cl[$(( _lr % ${#_cl[@]} ))]}
fi

exec taskset -c "$_cpus" "$@"
