#!/usr/bin/env bash
# Build mscclpp_bench twice on kolyoz: against the original MSCCL++ tree
# (~/Code/mscclpp/build -> Experiments/mscclpp_bench) and the const-reference
# patched worktree (~/Code/mscclpp-tuned/build -> Experiments/mscclpp_bench_tuned).
# Both trees are at the same base commit (v0.10.0, 6231b4f3); the patch is saved
# to Experiments/mscclpp-constref.patch. The binaries are RPATH-bound to their
# own build/lib so ldd resolves the right libmscclpp. CUDA 13.0, OpenMPI 5.0.10,
# sm_90. Every command line + md5sum goes to Experiments/build_sec43_extlibs.log.
set -euo pipefail
HERE="$(cd "$(dirname "$0")/../.." && pwd)"
MSCCLPP_ORIG=${MSCCLPP_ORIG:-$HOME/Code/mscclpp}
MSCCLPP_TUNED=${MSCCLPP_TUNED:-$HOME/Code/mscclpp-tuned}
CUDA_HOME=${CUDA_HOME:-/usr/local/cuda}
OMPI=${OMPI:-/opt/openmpi}
LOG=${LOG:-$HERE/Experiments/build_sec43_extlibs.log}
PATCH=$HERE/Experiments/mscclpp-constref.patch
NVCC=$CUDA_HOME/bin/nvcc

log() { printf '%s\n' "$*" | tee -a "$LOG"; }
run() { log "+ $*"; "$@"; }

log "=== build_mscclpp_kolyoz.sh $(date -u +%Y-%m-%dT%H:%M:%SZ) host=$(hostname)"
log "mscclpp      HEAD=$(git -C "$MSCCLPP_ORIG"  rev-parse HEAD) dirty=$(git -C "$MSCCLPP_ORIG"  status --porcelain | wc -l) lib=$(md5sum "$MSCCLPP_ORIG/build/lib/libmscclpp.so"  | cut -d' ' -f1)"
log "mscclpp-tuned HEAD=$(git -C "$MSCCLPP_TUNED" rev-parse HEAD) dirty=$(git -C "$MSCCLPP_TUNED" status --porcelain | wc -l) lib=$(md5sum "$MSCCLPP_TUNED/build/lib/libmscclpp.so" | cut -d' ' -f1)"
log "nvcc=$($NVCC --version | tail -1)"
log "src md5: $(md5sum "$HERE/Experiments/mscclpp_bench.cu")"

# retain the patch that distinguishes the two builds
git -C "$MSCCLPP_TUNED" diff > "$PATCH"
log "patch: $(md5sum "$PATCH") ($(grep -c '^diff --git' "$PATCH") files)"

build() {   # build <tree> <output>
  local TREE=$1 OUT=$2
  [ -f "$TREE/build/lib/libmscclpp.so" ] || { log "missing $TREE/build/lib/libmscclpp.so"; exit 1; }
  run $NVCC -O3 -std=c++17 -arch=sm_90 \
      -I"$TREE/include" -I"$TREE/build/include" -I"$OMPI/include" -I"$CUDA_HOME/include" \
      -Xcompiler -pthread \
      "$HERE/Experiments/mscclpp_bench.cu" -o "$OUT" \
      -L"$TREE/build/lib" -lmscclpp -L"$OMPI/lib" -lmpi -libverbs -lgdrapi \
      -L"$CUDA_HOME/lib64/stubs" -lcuda -lcudart \
      -Xlinker -rpath -Xlinker "$TREE/build/lib" -Xlinker -rpath -Xlinker "$OMPI/lib"
  log "built $OUT: $(md5sum "$OUT")"
  log "  ldd: $(ldd "$OUT" | grep -E 'libmscclpp|libmpi\.so|libibverbs|libgdrapi' | tr -s ' \t' ' ' | tr '\n' ';')"
}
build "$MSCCLPP_ORIG"  "$HERE/Experiments/mscclpp_bench"
build "$MSCCLPP_TUNED" "$HERE/Experiments/mscclpp_bench_tuned"
log "=== build_mscclpp_kolyoz.sh done $(date -u +%Y-%m-%dT%H:%M:%SZ)"
