#!/usr/bin/env bash
# Two-node launcher for the B200 pair. Drop-in replacement for the srun prefix
# the suite's run_*.sh scripts use; see the launcher() function in those files.
#
# Usage: b200_launch_mn.sh <total_ranks> <cmd> [args...]
#
# --map-by node round-robins ranks over the two hosts, so consecutive PEs are on
# *different* nodes. The suite pairs peer = mype+1, so this is what makes every
# measured transfer cross the fabric instead of staying on-host. (SLURM's cyclic
# distribution did the same job on kolyoz.)
#
# Both machines answer to the hostname "fal-b200", so the hostfile uses IPs, and
# b200_rank_wrap.sh gives each node a distinct name via LD_PRELOAD. Without that
# NVSHMEM treats all PEs as node-local and never touches the NICs -- see
# env/hostshim/hostshim.c.
#
# --mca coll basic,libnbc,self: the default han/tuned components abort
# MPI_Comm_split_type with MPI_ERR_TRUNCATE across these two hosts. MPI is only
# the bootstrap here (NVSHMEM carries all measured traffic), so the slower
# collective algorithms cost nothing that is being measured.
#
# B200_ROOT=1 (the default) runs everything as root, which IBGDA requires: the
# NIC UAR doorbell page cannot be mapped into GPU memory by an unprivileged user
# on driver 590.48.01, and NVSHMEM quietly falls back off the GPU-doorbell path
# when it fails. Set B200_ROOT=0 for an unprivileged run (valid for IBRC, and
# for confirming what the fallback path costs).
#
# Environment forwarding is done twice on purpose. sudo scrubs the caller's
# environment, so the NVSHMEM_* settings have to be re-applied to mpirun via
# `env`; and mpirun only forwards to *remote* ranks what -x names. Miss either
# and node 2's PEs silently run with default NVSHMEM settings, which would make
# every sweep compare a configured PE against an unconfigured one.
set -u
HERE="$(cd "$(dirname "$0")" && pwd)"
NP=$1; shift

HOSTFILE=${B200_HOSTFILE:-$HERE/b200_hosts}
MPI_HOME=${MPI_HOME:-/usr/mpi/gcc/openmpi-5.0.10rc2.2605121430}
MPIRUN=${MPIRUN:-$MPI_HOME/bin/mpirun}
B200_ROOT=${B200_ROOT:-1}

# Variables to carry across: NVSHMEM tuning, the wrapper's knobs, and the paths.
VARS=()
for v in $(compgen -e | grep -E '^(NVSHMEM_|B200_|CUDA_HOME$|MPI_HOME$)'); do VARS+=("$v"); done
VARS+=(PATH LD_LIBRARY_PATH)

XS=(); for v in "${VARS[@]}"; do XS+=(-x "$v"); done

MPI_ARGS=(--hostfile "$HOSTFILE" -np "$NP" --map-by node --bind-to none
          --mca coll basic,libnbc,self "${XS[@]}"
          "$HERE/b200_rank_wrap.sh" "$@")

if [[ "$B200_ROOT" == "1" ]]; then
  ENVS=(); for v in "${VARS[@]}"; do ENVS+=("$v=${!v-}"); done

  # NOT exec: the drivers wrap this script in `timeout N`, and that timeout runs
  # as the invoking user while the mpirun tree underneath runs as root. A
  # non-root process cannot signal a root one -- being its parent grants no
  # permission, because sudo's real UID is root, not just its effective UID. So
  # with a bare `exec sudo ...` every timeout in the suite is inert: observed a
  # `timeout 600` still alive after 63 minutes with its run holding GPUs on both
  # nodes, which silently contended with everything that ran after it.
  #
  # Staying alive as an unprivileged parent lets us catch the TERM and escalate
  # through sudo on both nodes. Assumes one launcher at a time, which is how the
  # run_*.sh drivers invoke it.
  sudo -n env "${ENVS[@]}" "$MPIRUN" --allow-run-as-root \
       --mca plm_rsh_agent "$HERE/b200_rsh_root.sh" "${MPI_ARGS[@]}" &
  MPID=$!

  # Exact process names (pkill -x matches comm, not the command line). Matching
  # command lines with `pkill -f` is NOT safe here: the pattern would also match
  # any interactive shell that happens to mention these names, including the one
  # driving the run, which self-kills the whole session.
  # comm is capped at 15 chars, hence the truncated hazard_bench entry.
  NAMES=(prterun prted ibgda_bench_372 hazard_bench_37 occ_bench_372)

  kill_desc() {   # recursively KILL a pid and its descendants
    local p=$1 c
    for c in $(pgrep -P "$p" 2>/dev/null); do kill_desc "$c"; done
    sudo -n kill -KILL "$p" 2>/dev/null
  }

  kill_tree() {
    trap - TERM INT
    sudo -n kill -TERM "$MPID" 2>/dev/null
    sleep 5
    kill_desc "$MPID"
    # Ranks on node 2 are not descendants of anything local -- they hang off the
    # prted started there over SSH -- so they need their own sweep.
    ssh -o BatchMode=yes -i "${B200_SSH_KEY:-$HOME/.ssh/id_rsa}" \
        -o UserKnownHostsFile="$HOME/.ssh/known_hosts" \
        "${B200_SSH_USER:-$(id -un)}@${B200_NODE2:-198.51.100.2}" \
        "for n in ${NAMES[*]}; do sudo -n pkill -KILL -x \$n; done" >/dev/null 2>&1
    for n in "${NAMES[@]}"; do sudo -n pkill -KILL -x "$n" 2>/dev/null; done
    exit 124          # same code GNU timeout would have reported
  }
  trap kill_tree TERM INT

  wait "$MPID"
  exit $?
else
  exec "$MPIRUN" "${MPI_ARGS[@]}"
fi
