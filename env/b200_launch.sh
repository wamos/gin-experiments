#!/usr/bin/env bash
# mpirun shim for the single-node B200 box: NP ranks on one node, each bound to
# the NUMA node its GPU actually sits on.
#
# The benchmarks all pick their device as (MPI shared-comm local rank % ndev),
# and this machine is GPU0-3 -> NUMA0, GPU4-7 -> NUMA1 (nvidia-smi topo -m), so
# 4 ranks per NUMA node is the mapping that keeps every rank local to its GPU
# and to the NIC on the same PCIe switch. PRRTE errors out on ppr:4:numa when
# NP < 4 (PMIX_ERR_UNPACK_INADEQUATE_SPACE), hence the clamp.
#
# Usage: b200_launch.sh <nranks> <cmd> [args...]
set -u
NP=$1; shift
PPR=$(( NP < 4 ? NP : 4 ))
exec mpirun -np "$NP" --map-by "ppr:$PPR:numa" --bind-to numa "$@"
