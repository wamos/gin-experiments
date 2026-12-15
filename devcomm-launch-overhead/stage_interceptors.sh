#!/usr/bin/env bash
# Builds the TorchPass interceptor in each given ticktock worktree and stages it for the image.
# Usage: stage_interceptors.sh HEAD=WORKTREE [HEAD=WORKTREE ...]
#   e.g. stage_interceptors.sh base=~/codex_repo/tp-base 3a=~/codex_repo/tp-3a 3b=~/codex_repo/tp-3b
set -euo pipefail
OUT="$(cd "$(dirname "$0")" && pwd)/interceptors"
for pair in "$@"; do
    head=${pair%%=*}
    tree=${pair#*=}
    (cd "$tree/torchpass" && bazel build //criu/network_interceptor:libnetwork_interceptor.so)
    mkdir -p "$OUT/$head"
    cp -fL "$tree/torchpass/bazel-bin/criu/network_interceptor/libnetwork_interceptor.so" "$OUT/$head/"
    chmod 0644 "$OUT/$head/libnetwork_interceptor.so"
    git -C "$tree" log -1 --format='%H %s' > "$OUT/$head/REVISION"
    echo "staged $head: $(cat "$OUT/$head/REVISION")"
done
