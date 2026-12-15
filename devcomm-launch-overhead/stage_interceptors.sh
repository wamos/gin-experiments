#!/usr/bin/env bash
# Builds the TorchPass interceptor and its http_proxy in each given ticktock worktree and stages
# them for the image (git-ignored). The proxy also needs a CA in ca/ (ca.crt, ca.key); see README.
# Usage: stage_interceptors.sh HEAD=WORKTREE [HEAD=WORKTREE ...]   (env: BAZEL_FLAGS, e.g. "-c opt")
#   e.g. stage_interceptors.sh base=~/codex_repo/tp-base 3a=~/codex_repo/tp-3a 3b=~/codex_repo/tp-3b
set -euo pipefail
OUT="$(cd "$(dirname "$0")" && pwd)/interceptors"
LIB=//criu/network_interceptor:libnetwork_interceptor.so
PROXY=//criu/http_proxy/server:http_proxy
for pair in "$@"; do
    head=${pair%%=*}
    tree=${pair#*=}
    mkdir -p "$OUT/$head"
    (
        cd "$tree/torchpass"
        # shellcheck disable=SC2086
        bazel build ${BAZEL_FLAGS:-} "$LIB" "$PROXY"
        for t in "$LIB" "$PROXY"; do
            # shellcheck disable=SC2086
            f=$(bazel cquery ${BAZEL_FLAGS:-} "$t" --output=files 2>/dev/null | head -1)
            cp -fL "$f" "$OUT/$head/"
        done
    )
    chmod 0755 "$OUT/$head/libnetwork_interceptor.so" "$OUT/$head/http_proxy"
    echo "$(git -C "$tree" log -1 --format='%H %s') ${BAZEL_FLAGS:-}" > "$OUT/$head/REVISION"
    echo "staged $head: $(cat "$OUT/$head/REVISION")"
done
