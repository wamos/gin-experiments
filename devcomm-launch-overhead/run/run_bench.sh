#!/usr/bin/env bash
# In the image: runs the bench without the interceptor, then with each staged head's build.
# Usage: run_bench.sh OUT_DIR [REPS]; CUTOFF_HEADS lists heads also run with the launch cut off.
set -u
OUT=${1:-/out}
REPS=${2:-3}
export NCCL_NVLS_ENABLE=0 NCCL_DEBUG=${NCCL_DEBUG:-WARN}
mkdir -p "$OUT"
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
heads=$(ls /opt/gin/interceptors 2>/dev/null)
for rep in $(seq 1 "$REPS"); do
    run none "$rep"
    for h in $heads; do
        run "$h" "$rep" LD_PRELOAD=/opt/gin/interceptors/$h/libnetwork_interceptor.so
    done
    for h in ${CUTOFF_HEADS:-}; do
        run "$h-cutoff" "$rep" LD_PRELOAD=/opt/gin/interceptors/$h/libnetwork_interceptor.so \
            TORCHPASS_DEVCOMM_LAUNCH_CUT=0
    done
done
echo "=== done $(date -u +%FT%TZ)"
