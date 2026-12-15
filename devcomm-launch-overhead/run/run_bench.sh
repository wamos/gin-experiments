#!/usr/bin/env bash
# In the image: runs the bench without the interceptor, then with each staged head's build.
# Usage: run_bench.sh OUT_DIR [REPS]
#   env: SESSION_IP and NCCL_SOCKET_IFNAME (the node's address and interface, as the pod's),
#        CUTOFF_HEADS (heads also run with the launch cut off).
set -u
OUT=${1:-/out}
REPS=${2:-3}
: "${SESSION_IP:?SESSION_IP is required}"
export NCCL_NVLS_ENABLE=0 NCCL_DEBUG=${NCCL_DEBUG:-WARN} NCCL_SOCKET_IFNAME
# As the DevComm migration harness runs it: enforce records the LSA reservations that arm the hooks.
export NCCL_CUMEM_ENABLE=1 NCCL_SYM_NOWIN_ENABLE=0 TORCHPASS_NCCL_SHADOW_REPLAY=enforce \
    TORCHPASS_NCCL_SHADOW_REPLAY_SELF_TEST=0
mkdir -p "$OUT" /tmp/state
# What launchpad gives the interceptor: identity, pod IPs, its proxy and the proxy's CA.
echo "$SESSION_IP $SESSION_IP" > /tmp/pod_ips.txt
export TORCHPASS_JOB_UUID=6f1d2c3b-4a5e-4f60-8a7b-9c0d1e2f3a4b TORCHPASS_JOB_ID=launch-bench \
    TORCHPASS_POD_ID=launch-bench-pod GROUP_RANK=0 RANK=0 LOCAL_RANK=0 \
    TORCHPASS_POD_IPS_FILE=/tmp/pod_ips.txt TORCHPASS_MY_POD_SESSION_IP="$SESSION_IP" \
    TORCHPASS_STATE_DIR=/tmp/state TORCHPASS_HTTP_PROXY_CA_CERT=/opt/gin/ca/ca.crt \
    TORCHPASS_HTTP_PROXY_CA_KEY=/opt/gin/ca/ca.key
run() {  # name rep [env...]
    local name=$1 rep=$2
    shift 2
    mkdir -p "$OUT/log-$name-$rep"
    echo "=== $name rep=$rep $(date -u +%FT%TZ)"
    env TORCHPASS_LOG_DIR="$OUT/log-$name-$rep" "$@" launch_overhead_bench \
        > "$OUT/$name-$rep.txt" 2> "$OUT/$name-$rep.err"
    echo "rc=$?"
    sed "s/^BENCH /BENCH head=$name rep=$rep /" "$OUT/$name-$rep.txt" >> "$OUT/all.txt"
}
with_head() {  # head: the env that preloads that head's interceptor and points at its proxy
    echo "LD_PRELOAD=/opt/gin/interceptors/$1/libnetwork_interceptor.so" \
        "TORCHPASS_HTTP_PROXY_BIN=/opt/gin/interceptors/$1/http_proxy"
}
heads=$(ls /opt/gin/interceptors 2>/dev/null)
if [[ -n "${ONLY_HEAD:-}" ]]; then  # one run of one head (none for no interceptor), for profiling
    if [[ "$ONLY_HEAD" == none ]]; then run none 1; else
        # shellcheck disable=SC2046
        run "$ONLY_HEAD" 1 $(with_head "$ONLY_HEAD")
    fi
    exit 0
fi
for rep in $(seq 1 "$REPS"); do
    run none "$rep"
    for h in $heads; do
        # shellcheck disable=SC2046
        run "$h" "$rep" $(with_head "$h")
    done
    for h in ${CUTOFF_HEADS:-}; do
        # shellcheck disable=SC2046
        run "$h-cutoff" "$rep" $(with_head "$h") TORCHPASS_DEVCOMM_LAUNCH_CUT=0
    done
done
echo "=== done $(date -u +%FT%TZ)"
