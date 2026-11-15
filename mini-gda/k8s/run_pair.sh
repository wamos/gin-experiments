#!/usr/bin/env bash
# Runs one mini-gda binary as two pods (rank 0 on NODE0, rank 1 on NODE1) and saves both logs.
# Usage: run_pair.sh <mgda|mgda_bench_o5p2d> [binary args...]
set -euo pipefail

BIN="${1:?usage: run_pair.sh <binary> [args...]}"
shift
ARGS=("$@")

NODE0="${NODE0:-bb2}"
NODE1="${NODE1:-bb3}"
PEER_HOST="${PEER_HOST:-10.0.30.47}"          # rank 0's node address, reachable from NODE1
GPU="${GPU:-0}"
IMAGE="${IMAGE:-docker.io/gin-experiments/mini-gda:dev}"
NAMESPACE="${NAMESPACE:-gin-experiments}"
PORT="${PORT:-18515}"
TIMEOUT_S="${TIMEOUT_S:-600}"
KUBECTL="${KUBECTL:-ssh -o BatchMode=yes bb0 sudo -n kubectl --kubeconfig /etc/kubernetes/admin.conf}"
RUN_ID="${RUN_ID:-$(TZ=America/Los_Angeles date +%Y%m%d-%H%M%S)-${BIN}}"
LOG_DIR="${LOG_DIR:-$HOME/codex_repo/logs/gin-experiments/${RUN_ID}}"
NAME="$(echo "mgda-${RUN_ID}" | tr '[:upper:]_' '[:lower:]-' | cut -c1-50)"

args_yaml() {
    local a out=""
    for a in "${ARGS[@]}"; do out+="\"${a}\", "; done
    echo "[${out%, }]"
}

pod_yaml() {
    local rank="$1" node="$2" peer_env=""
    if [[ "$rank" == 1 ]]; then
        peer_env="        - {name: MGDA_PEER_HOST, value: \"${PEER_HOST}\"}"
    fi
    cat <<EOF
---
apiVersion: v1
kind: Pod
metadata:
  name: ${NAME}-r${rank}
  namespace: ${NAMESPACE}
  labels: {app: mini-gda, run: ${NAME}}
spec:
  nodeName: ${node}
  restartPolicy: Never
  hostNetwork: true
  runtimeClassName: nvidia
  containers:
    - name: mgda
      image: ${IMAGE}
      imagePullPolicy: Never
      command: ["/opt/gin/bin/${BIN}"]
      args: $(args_yaml)
      env:
        - {name: MGDA_RANK, value: "${rank}"}
        - {name: MGDA_PORT, value: "${PORT}"}
        - {name: CUDA_VISIBLE_DEVICES, value: "${GPU}"}
${peer_env}
      securityContext: {privileged: true}
      resources:
        limits: {nvidia.com/gpu: 8}
      volumeMounts:
        - {name: infiniband, mountPath: /dev/infiniband}
  volumes:
    - name: infiniband
      hostPath: {path: /dev/infiniband}
EOF
}

manifest() {
    cat <<EOF
apiVersion: v1
kind: Namespace
metadata:
  name: ${NAMESPACE}
EOF
    pod_yaml 0 "$NODE0"
    pod_yaml 1 "$NODE1"
}

mkdir -p "$LOG_DIR"
manifest > "$LOG_DIR/manifest.yaml"
echo "run ${NAME}: ${BIN} ${ARGS[*]} -> ${LOG_DIR}"
$KUBECTL apply -f - < "$LOG_DIR/manifest.yaml"

deadline=$(( $(date +%s) + TIMEOUT_S ))
while :; do
    # custom-columns has no spaces or braces, so it survives the ssh hop in KUBECTL.
    phases="$($KUBECTL -n "$NAMESPACE" get pods -l "run=${NAME}" --no-headers \
        -o custom-columns=PHASE:.status.phase | tr '\n' ' ')"
    echo "  phases: ${phases}"
    if [[ "$phases" != *Pending* && "$phases" != *Running* && -n "$phases" ]]; then break; fi
    if (( $(date +%s) > deadline )); then echo "  timeout after ${TIMEOUT_S}s"; break; fi
    sleep 5
done

for r in 0 1; do
    $KUBECTL -n "$NAMESPACE" logs "${NAME}-r${r}" > "$LOG_DIR/rank${r}.log" 2>&1 || true
    $KUBECTL -n "$NAMESPACE" get pod "${NAME}-r${r}" -o yaml > "$LOG_DIR/rank${r}.pod.yaml" 2>&1 || true
done
$KUBECTL -n "$NAMESPACE" delete pods -l "run=${NAME}" --wait=false > /dev/null || true
echo "phases: ${phases}"
echo "logs: ${LOG_DIR}"
