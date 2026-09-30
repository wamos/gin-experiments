#!/usr/bin/env bash
# Single-node P-RoCE launcher: runs <cmd> as NP ranks on this machine under a
# ROOT mpirun (IBGDA's GPU mapping of the NIC doorbell needs root here, see
# env/b200_rsh_root.sh), each rank through env/proce_rank_wrap.sh.
#
#   proce_launch.sh <np> <timeout_s> <cmd> [args...]
#
# The whole environment is forwarded (sudo --preserve-env); the timeout runs
# as root so that it can actually kill the root mpirun tree (a timeout run as
# the invoking user cannot signal it; see env/b200_launch_mn.sh). Exit 124 on
# timeout.
set -u
HERE="$(cd "$(dirname "$0")" && pwd)"
NP=$1 TO=$2; shift 2
MPI_HOME=${MPI_HOME:-/usr/mpi/gcc/openmpi-5.0.10rc2.2605121430}
exec sudo --preserve-env PATH="$MPI_HOME/bin:$PATH" \
  timeout -k 15 "$TO" "$MPI_HOME/bin/mpirun" --allow-run-as-root \
  -np "$NP" --host localhost:"$NP" --bind-to none \
  --mca btl self,tcp --mca coll_hcoll_enable 0 \
  "$HERE/proce_rank_wrap.sh" "$@"
