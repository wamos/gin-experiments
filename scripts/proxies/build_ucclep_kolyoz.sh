#!/usr/bin/env bash
# Build ucclep_bench against ~/Code/uccl (main @ a3d520e) on kolyoz, one binary
# per proxy thread count: Experiments/ucclep_bench_T<k>. Mirrors
# the MN5 build with kolyoz paths (CUDA 13.0, OpenMPI 5.0.10, sm_90).
# peermem present, but USE_DMABUF works on the open driver too — keep it.
# sec43: default TS="1 2 4 8" (r4 worker sweep); every command line and the
# resulting md5sums are appended to Experiments/build_sec43_extlibs.log.
set -euo pipefail
HERE="$(cd "$(dirname "$0")/../.." && pwd)"
UCCL_SRC=${UCCL_SRC:-$HOME/Code/uccl}
TS=${TS:-"1 2 4 8"}
CUDA_HOME=${CUDA_HOME:-/usr/local/cuda}
OMPI=${OMPI:-/opt/openmpi}
EP=$UCCL_SRC/ep
LOG=${LOG:-$HERE/Experiments/build_sec43_extlibs.log}

log() { printf '%s\n' "$*" | tee -a "$LOG"; }
run() { log "+ $*"; "$@"; }

log "=== build_ucclep_kolyoz.sh $(date -u +%Y-%m-%dT%H:%M:%SZ) host=$(hostname) TS='$TS'"
log "uccl HEAD=$(git -C "$UCCL_SRC" rev-parse HEAD) dirty=$(git -C "$UCCL_SRC" status --porcelain | wc -l)"
log "nvcc=$($CUDA_HOME/bin/nvcc --version | tail -1) g++=$(g++ --version | head -1)"
log "src md5: $(md5sum "$HERE/Experiments/ucclep_bench.cu")"

if ! grep -q "ifndef kNumProxyThs" "$EP/include/common.hpp"; then
  sed -i 's/^#define kChannelPerProxy 8$/#ifndef kChannelPerProxy\n#define kChannelPerProxy 8\n#endif/' \
      "$EP/include/common.hpp"
  sed -i 's/^#define kNumProxyThs 4$/#ifndef kNumProxyThs\n#define kNumProxyThs 4\n#endif/' \
      "$EP/include/common.hpp"
  log "patched $EP/include/common.hpp (#ifndef kNumProxyThs/kChannelPerProxy)"
fi
log "common.hpp md5: $(md5sum "$EP/include/common.hpp")"

NVCC=$CUDA_HOME/bin/nvcc
COMMON_FLAGS="-O3 -std=c++17 -DUSE_DMABUF -I$EP/include -I$UCCL_SRC/include -I$OMPI/include -I$CUDA_HOME/include"
CXXFLAGS="$COMMON_FLAGS -Wno-interference-size -Wno-unused-function -fPIC -pthread"
LIBS="-L$OMPI/lib -lmpi -L$CUDA_HOME/lib64 -lcudart -L$CUDA_HOME/lib64/stubs -lcuda -libverbs -lnuma -lpthread"

for T in $TS; do
  B=$HERE/Experiments/.build_ucclep_T$T
  mkdir -p "$B"
  log "=== T=$T -> $B"
  pids=()
  for src in proxy rdma common uccl_proxy fifo cxi_transport; do
    run g++ $CXXFLAGS -DkNumProxyThs=$T -c "$EP/src/$src.cpp" -o "$B/$src.o" & pids+=($!)
  done
  run g++ $CXXFLAGS -DkNumProxyThs=$T -c "$EP/src/adaptive_sleeper.cc" -o "$B/adaptive_sleeper.o" & pids+=($!)
  for p in "${pids[@]}"; do wait "$p"; done   # fail loudly (set -e) if any compile failed
  run $NVCC -arch=sm_90 -O3 -std=c++17 -DUSE_DMABUF -DkNumProxyThs=$T \
        --expt-relaxed-constexpr -Xcompiler "-pthread -Wno-interference-size" \
        -I$EP/include -I$UCCL_SRC/include -I$OMPI/include \
        -c "$HERE/Experiments/ucclep_bench.cu" -o "$B/ucclep_bench.o"
  run g++ -o "$HERE/Experiments/ucclep_bench_T${T}" "$B"/*.o $LIBS -pthread
  log "built Experiments/ucclep_bench_T${T}: $(md5sum "$HERE/Experiments/ucclep_bench_T${T}")"
done
log "=== build_ucclep_kolyoz.sh done $(date -u +%Y-%m-%dT%H:%M:%SZ)"
