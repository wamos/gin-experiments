#!/usr/bin/env bash
# Per-rank wrapper for the single-node P-RoCE campaign (fal-b200-b, 2026-09-16).
#
# Both PEs run on this machine; each gets its own GPU and its own NIC, so an
# RDMA operation leaves one NIC and enters the other through the RoCE fabric.
#   PROCE_GPUS  comma list indexed by local rank   (default 4,5)
#   PROCE_NICS  comma list of NIC *indices*, same indexing (default 4,5);
#               index N is the Nth device of `ibv_devinfo -l` (gpuNrdma0)
#   PROCE_CPUS  CPU list for every rank            (default NUMA1)
# GPU4/NIC4 and GPU5/NIC5 are PIX (one PCIe switch), NUMA1.
#
# Exports for the rank: CUDA_VISIBLE_DEVICES (one GPU), PROCE_DEV (device
# name), NVSHMEM_HCA_LIST=<dev>:1 and NCCL_IB_HCA==<dev>:1 unless the caller
# already set them. Any argument equal to @DEV@ is replaced by PROCE_DEV
# (mini-proxy takes its NIC on the command line).
set -u
_lr=${OMPI_COMM_WORLD_LOCAL_RANK:-0}
IFS=',' read -ra _g <<< "${PROCE_GPUS:-4,5}"
IFS=',' read -ra _n <<< "${PROCE_NICS:-4,5}"
export CUDA_VISIBLE_DEVICES=${_g[$(( _lr % ${#_g[@]} ))]}
mapfile -t _devs < <(ibv_devinfo -l | tail -n +2 | sed 's/[[:space:]]//g' | grep -v '^$')
_i=${_n[$(( _lr % ${#_n[@]} ))]}
export PROCE_DEV=${_devs[$_i]:?no HCA at index $_i}
[[ -n "${PROCE_KEEP_HCA:-}" ]] || {
  export NVSHMEM_HCA_LIST="$PROCE_DEV:1"
  export NCCL_IB_HCA="=$PROCE_DEV:1"
}
# PROCE_CPUS may be '|'-separated, indexed by local rank (both ranks share
# this host; CPU proxies need disjoint worker cores). @CPUBASE@ becomes the
# first CPU of the rank's list plus PROCE_CPUBASE_OFF (default 4), leaving
# the first cores to the rank's main thread and library threads.
_cpus=${PROCE_CPUS:-56-111,168-223}
if [[ "$_cpus" == *"|"* ]]; then
  IFS='|' read -ra _cl <<< "$_cpus"; _cpus=${_cl[$(( _lr % ${#_cl[@]} ))]}
fi
_c0=${_cpus%%[-,]*}
export PROCE_CPUBASE=$(( _c0 + ${PROCE_CPUBASE_OFF:-4} ))
args=()
for a in "$@"; do
  case "$a" in
    @DEV@) args+=("$PROCE_DEV") ;;
    @CPUBASE@) args+=("$PROCE_CPUBASE") ;;
    *) args+=("$a") ;;
  esac
done
exec taskset -c "$_cpus" "${args[@]}"
