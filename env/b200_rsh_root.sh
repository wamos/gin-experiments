#!/usr/bin/env bash
# PRRTE remote-launch agent that starts the remote daemon as root.
#
# IBGDA needs its ranks to run as root on both nodes: mapping the NIC's UAR
# doorbell page into the GPU address space (cuMemHostRegister with
# CU_MEMHOSTREGISTER_IOMEMORY) returns "operation not permitted" for an
# unprivileged user on driver 590.48.01, and NVSHMEM then silently falls back
# off the GPU-doorbell path -- see Experiments/uar_map_test.c, which reports
# exit 2 as an unprivileged user and exit 0 as root on both machines.
#
# The whole mpirun therefore runs under sudo on node 1. Running only the ranks
# as root under an unprivileged mpirun does NOT work: PMIx rendezvous succeeds
# but NVSHMEM init hangs (reproduced twice, 2026-08-02).
#
# root has no SSH key to node 2, and rather than create a persistent root trust
# relationship between the machines, this agent reuses privileges that already
# exist: the invoking user's SSH key gets us onto the remote host, and that
# user's passwordless sudo there elevates the daemon. Nothing is installed and
# nothing needs undoing.
#
# PRRTE invokes the agent as: <agent> <hostname> <command> [args...]
#
# Usage: --mca plm_rsh_agent /path/to/b200_rsh_root.sh
# The identity and known_hosts are named explicitly because this script runs as
# root (mpirun is under sudo), and root's own ~/.ssh has no key for node 2.
# They default to the invoking user's (SUDO_USER); B200_SSH_USER and
# B200_SSH_KEY override (b200_launch_mn.sh forwards B200_* through sudo).
# PRRTE does not hand us a bare argv -- the "command" is a shell snippet (it
# sources .profile, exports PRTE_PREFIX, then execs prted). Passing that to
# `sudo -n` directly makes sudo print its usage message and exit, leaving the
# remote ranks unprivileged. So the snippet is re-quoted and handed to a root
# shell instead.
set -u
host=$1; shift
cmd="$*"
SSH_USER=${B200_SSH_USER:-${SUDO_USER:-$(id -un)}}
SSH_HOME=$(getent passwd "$SSH_USER" | cut -d: -f6)
exec ssh -o BatchMode=yes \
     -i "${B200_SSH_KEY:-$SSH_HOME/.ssh/id_rsa}" \
     -o UserKnownHostsFile="$SSH_HOME/.ssh/known_hosts" \
     -o StrictHostKeyChecking=accept-new \
     "$SSH_USER@$host" "sudo -n bash -c $(printf '%q' "$cmd")"
