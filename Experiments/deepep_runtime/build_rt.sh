#!/usr/bin/env bash
# Instrumentable DeepEP legacy build for the deepep_runtime experiment.
#
#   ./build_rt.sh patch  OUT=<dir>  reset $RT's csrc to dd758ca, apply instrument_ll.py, archive the diff
#   ./build_rt.sh tu     OUT=<dir>  compile only internode_ll.cu, production (from $DEEPEP) and
#                                   instrumented (from $RT), with the production nvcc command
#                                   (build_legacy.sh flags) -> ptxas -v resource logs; needs the
#                                   deepep_causal helpers (not in this repository) under $CAUSAL
#   ./build_rt.sh full   OUT=<dir>  python setup.py build_ext --inplace in $RT with the production
#                                   toolchain; archives hashes and the build log
#
# $DEEPEP is the installed production checkout (never modified); $RT is a separate clone at the
# same commit whose third-party/fmt was copied from $DEEPEP (same submodule commit a4c7e17).
# The reference build used CUDA 13.0 and GCC 12.3 (GCC_BIN).
set -eu
MODE=${1:?patch|tu|full}
HERE=$(cd "$(dirname "$0")" && pwd)
DEEPEP=${DEEPEP:-$HOME/Code/DeepEP}
RT=${RT:-$HOME/Code/DeepEP-rt}
VENV=${VENV:-$HOME/Code/deepep-venv}
CAUSAL=${CAUSAL:-$HERE/../deepep_causal}
PIN=dd758caf451848bd150e1046af3d0a73e5fff38d
OUT=$(realpath -m "${OUT:?OUT=<dir>}")
mkdir -p "$OUT"
export CUDA_HOME=${CUDA_HOME:-/usr/local/cuda}
GCC_BIN=${GCC_BIN:-/usr/bin}
export PATH=$CUDA_HOME/bin:$GCC_BIN:$PATH
export CC=$GCC_BIN/gcc CXX=$GCC_BIN/g++

case $MODE in
patch)
  [ "$(git -C "$RT" rev-parse HEAD)" = "$PIN" ] || { echo "RT not at $PIN"; exit 1; }
  git -C "$RT" checkout -- csrc
  python3 "$HERE/instrument_ll.py" "$RT"
  git -C "$RT" diff -- csrc > "$OUT/instrumentation.patch"
  md5sum "$OUT/instrumentation.patch" "$HERE/instrument_ll.py" | tee "$OUT/patch.md5"
  ;;
tu)
  for v in production:$DEEPEP instrumented:$RT; do
    name=${v%%:*} src=${v#*:}
    DEEPEP=$src OUT=$OUT/$name VARIANTS=intact FILES=internode_ll.cu "$CAUSAL/build_legacy.sh"
    python3 "$CAUSAL/ptxaslog.py" "$OUT/$name/intact/build_internode_ll.log" > "$OUT/$name/ptxas_internode_ll.csv"
    python3 "$CAUSAL/resusage.py" "$OUT/$name/intact/internode_ll.o" > "$OUT/$name/resusage_internode_ll.csv"
  done
  ;;
full)
  set +eu
  # setup.py passes -l:libnccl.so.2 without a -L for the wheel's lib dir
  export LIBRARY_PATH=$VENV/lib/python3.12/site-packages/nvidia/nccl/lib${LIBRARY_PATH:+:$LIBRARY_PATH}
  source "$VENV/bin/activate"
  cd "$RT"
  {
    echo "date $(date -u +%FT%TZ) host $(hostname)"
    echo "commit $(git rev-parse HEAD) dirty: $(git status --short | tr '\n' ' ')"
    echo "nvcc $(nvcc --version | grep release)"
    echo "gcc $($CXX --version | head -1)"
    echo "TORCH_CUDA_ARCH_LIST=${TORCH_CUDA_ARCH_LIST:-unset(9.0 default)} DISABLE_AGGRESSIVE_PTX_INSTRS=${DISABLE_AGGRESSIVE_PTX_INSTRS:-unset(1 default)}"
    python -m pip list 2>/dev/null | grep -i 'nvshmem\|nccl\|^torch '
  } > "$OUT/build_env.txt"
  MAX_JOBS=${MAX_JOBS:-32} python setup.py build_ext --inplace > "$OUT/build_full.log" 2>&1
  so=$(ls deep_ep/_C*.so)
  md5sum "$so" csrc/kernels/legacy/internode_ll.cu csrc/kernels/legacy/ibgda_device.cuh csrc/kernels/legacy/api.cuh \
         csrc/kernels/legacy/compiled.cuh csrc/legacy/buffer.hpp | tee "$OUT/binary.md5"
  cp build/temp.linux-x86_64-cpython-312/build.ninja "$OUT/build.ninja"
  ;;
esac
