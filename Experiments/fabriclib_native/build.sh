#!/usr/bin/env bash
# Build fabriclib_native against pplx-garden @ 2446003 (the pplx-garden
# repository, fabric-lib), checked out next to this repository (PPLX_GARDEN).
# Needs: rustup toolchain 1.91.0 (~/.cargo), libfabric 1.21.0 in LIBFABRIC_HOME
# (built from the release tarball, providers tcp/sockets only; the crate links
# -lfabric but the verbs provider path never touches it), libclang 17
# (LIBCLANG_PATH) + its builtin headers for bindgen, CUDA 13.0.
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
export PATH=$HOME/.cargo/bin:$PATH
export LIBCLANG_PATH=${LIBCLANG_PATH:-/usr/lib64}
export BINDGEN_EXTRA_CLANG_ARGS=${BINDGEN_EXTRA_CLANG_ARGS:-"-I/usr/lib/clang/17/include"}
export CUDA_HOME=${CUDA_HOME:-/usr/local/cuda}
export LIBFABRIC_HOME=${LIBFABRIC_HOME:-$HOME/opt/libfabric}
PPLX_GARDEN=${PPLX_GARDEN:-$HERE/../../../pplx-garden}
cd "$HERE"
cargo build --release "$@"
ls -l target/release/fabriclib_native
md5sum target/release/fabriclib_native
( cd "$PPLX_GARDEN" && echo "pplx-garden $(git rev-parse HEAD) dirty=$(git status --porcelain | wc -l)" )
