#!/usr/bin/env bash
# Profiles single bench cases with perf on one node: for each CASE, runs HEAD's interceptor
# (or none) with BENCH_PROFILE_CASE in a container and samples rank 0 from the host.
# Usage: run/profile_node.sh NODE HEAD CASE [CASE...]   (env: JUMP, GPUS, BENCH_CPUS, SECONDS_PER_CASE)
# Cases: plain plain8 lsa devcomm devcomm8 via_table via_devcomm_copy htod4k table_copy dtod_window
set -euo pipefail
NODE="${1:?node}"; HEAD="${2:?head}"; shift 2
JUMP="${JUMP:-cw-bastion1}"; GPUS="${GPUS:-0,1}"; HOST_DIR="${HOST_DIR:-/mnt/nvr/devcomm-launch-overhead}"
BENCH_CPUS="${BENCH_CPUS:-10,12,14,16,18,20,22,24,26}"
SECONDS_PER_CASE="${SECONDS_PER_CASE:-12}"
IMAGE=docker.io/gin-experiments/devcomm-launch-overhead:dev
SSH=(ssh -o BatchMode=yes -o ServerAliveInterval=30 ${JUMP:+-J "$JUMP"})
RUN_ID="$(TZ=America/Los_Angeles date +%Y%m%d-%H%M%S)-profile-$HEAD"
REMOTE="$HOST_DIR/runs/$RUN_ID"
LOCAL="${LOCAL_LOGS:-$HOME/codex_repo/logs/devcomm-launch-overhead}/$RUN_ID"
mkdir -p "$LOCAL"
cd "$(dirname "$0")/../.."
bazel build //devcomm-launch-overhead:load --output_groups=+tarball
TAR=$(bazel cquery //devcomm-launch-overhead:load --output_groups=+tarball --output=files 2>/dev/null | grep tar | head -1)
"${SSH[@]}" "$NODE" "sudo -n mkdir -p $HOST_DIR && sudo -n chown \$(id -u):\$(id -g) $HOST_DIR && mkdir -p $REMOTE"
"${SSH[@]}" "$NODE" "cat > $HOST_DIR/image.tar" < "$TAR"
"${SSH[@]}" "$NODE" "sudo -n ctr -n k8s.io images import $HOST_DIR/image.tar >/dev/null"
read -r IFACE SESSION_IP < <("${SSH[@]}" "$NODE" "ip -o -4 route get 1.1.1.1" |
    sed -n 's/.* dev \([^ ]*\).* src \([^ ]*\).*/\1 \2/p')
for CASE in "$@"; do
    out="$REMOTE/$CASE"
    # The container runs in the background; perf attaches to rank 0 (the oldest bench process).
    "${SSH[@]}" "$NODE" "mkdir -p $out && (sudo -n ctr -n k8s.io run --rm --privileged --net-host \
        --gpus ${GPUS%%,*} --env CUDA_VISIBLE_DEVICES=$GPUS --env CUDA_DEVICE_ORDER=PCI_BUS_ID \
        --env SESSION_IP=$SESSION_IP --env NCCL_SOCKET_IFNAME=$IFACE --env BENCH_CPUS=$BENCH_CPUS \
        --env ONLY_HEAD=$HEAD --env BENCH_PROFILE_CASE=$CASE \
        --env BENCH_PROFILE_SECONDS=$((SECONDS_PER_CASE + 8)) \
        --mount type=bind,src=$out,dst=/out,options=rbind:rw \
        $IMAGE dlo-$RUN_ID-$CASE /opt/gin/bin/run_bench.sh /out > $out/console.log 2>&1 &)"
    "${SSH[@]}" "$NODE" "for i in \$(seq 1 120); do grep -q 'profile case=' $out/*-1.txt 2>/dev/null && break; sleep 1; done; \
        pid=\$(pgrep -o -f '^launch_overhead_bench'); echo \"case=$CASE pid=\$pid\"; sleep 2; \
        sudo -n perf record -q -F 1999 -g -p \$pid -o $out/perf.data -- sleep $SECONDS_PER_CASE >/dev/null 2>&1; \
        sudo -n perf report -i $out/perf.data --stdio --no-children --sort dso,symbol --percent-limit 0.5 \
            2>/dev/null | grep -v '^#' | grep -v '^$' | grep '%' | head -40 > $out/top.txt; \
        sudo -n chown -R \$(id -u):\$(id -g) $out; \
        for i in \$(seq 1 60); do sudo -n ctr -n k8s.io tasks ls -q | grep -q dlo-$RUN_ID-$CASE || break; sleep 1; done"
done
"${SSH[@]}" "$NODE" "cd $REMOTE && tar --exclude=perf.data -cf - ." | tar -C "$LOCAL" -xf -
for CASE in "$@"; do echo "== $CASE"; head -25 "$LOCAL/$CASE/top.txt"; done | tee "$LOCAL/profile.txt"
echo "results: $LOCAL"
