#!/usr/bin/env bash
# Builds the image, imports it on one node and runs the bench there in a container, then copies
# the results to the local log directory.
# Usage: run/run_node.sh NODE RUN_NAME [REPS]   (env: JUMP, GPUS, BENCH_CPUS, CUTOFF_HEADS, HOST_DIR)
set -euo pipefail
NODE="${1:?node}"; NAME="${2:?run name}"; REPS="${3:-3}"
JUMP="${JUMP:-cw-bastion1}"; GPUS="${GPUS:-0,1}"; HOST_DIR="${HOST_DIR:-/mnt/nvr/devcomm-launch-overhead}"
BENCH_CPUS="${BENCH_CPUS:-10,12,14,16,18,20,22,24,26}" # GPU 0's NUMA node on bb2/bb3
IMAGE=docker.io/gin-experiments/devcomm-launch-overhead:dev
SSH=(ssh -o BatchMode=yes -o ServerAliveInterval=30 ${JUMP:+-J "$JUMP"})
RUN_ID="$(TZ=America/Los_Angeles date +%Y%m%d-%H%M%S)-${NAME}"
REMOTE="$HOST_DIR/runs/$RUN_ID"
LOCAL="${LOCAL_LOGS:-$HOME/codex_repo/logs/devcomm-launch-overhead}/$RUN_ID"
mkdir -p "$LOCAL"
cd "$(dirname "$0")/../.."
bazel build //devcomm-launch-overhead:load --output_groups=+tarball
TAR=$(bazel cquery //devcomm-launch-overhead:load --output_groups=+tarball --output=files 2>/dev/null | grep tar | head -1)
cp devcomm-launch-overhead/interceptors/*/REVISION "$LOCAL/" 2>/dev/null || true
for f in devcomm-launch-overhead/interceptors/*/REVISION; do
    [[ -f $f ]] && echo "$(basename "$(dirname "$f")") $(cat "$f")"
done > "$LOCAL/heads.txt"
"${SSH[@]}" "$NODE" "sudo -n mkdir -p $HOST_DIR && sudo -n chown \$(id -u):\$(id -g) $HOST_DIR && mkdir -p $REMOTE"
"${SSH[@]}" "$NODE" "cat > $HOST_DIR/image.tar" < "$TAR"
"${SSH[@]}" "$NODE" "sudo -n ctr -n k8s.io images import $HOST_DIR/image.tar >/dev/null"
# The node's default-route address and interface stand in for the pod's (host network).
read -r IFACE SESSION_IP < <("${SSH[@]}" "$NODE" "ip -o -4 route get 1.1.1.1" |
    sed -n 's/.* dev \([^ ]*\).* src \([^ ]*\).*/\1 \2/p')
echo "session ip $SESSION_IP on $IFACE" | tee "$LOCAL/session.txt"
# --privileged exposes every GPU, so CUDA_VISIBLE_DEVICES picks them.
"${SSH[@]}" "$NODE" "sudo -n ctr -n k8s.io run --rm --privileged --net-host --gpus ${GPUS%%,*} \
    --env CUDA_VISIBLE_DEVICES=$GPUS --env CUDA_DEVICE_ORDER=PCI_BUS_ID \
    --env CUTOFF_HEADS='${CUTOFF_HEADS:-}' --env SESSION_IP=$SESSION_IP \
    --env NCCL_SOCKET_IFNAME=$IFACE --env BENCH_CPUS=$BENCH_CPUS \
    --mount type=bind,src=$REMOTE,dst=/out,options=rbind:rw \
    $IMAGE dlo-$RUN_ID /opt/gin/bin/run_bench.sh /out $REPS" | tee "$LOCAL/console.log"
"${SSH[@]}" "$NODE" "tar -C $REMOTE -cf - ." | tar -C "$LOCAL" -xf -
python3 devcomm-launch-overhead/summarize.py "$LOCAL/all.txt" | tee "$LOCAL/summary.md"
echo "results: $LOCAL"
