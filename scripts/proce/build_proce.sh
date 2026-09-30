#!/usr/bin/env bash
# Build record for the single-node P-RoCE campaign (fal-b200-b, 2026-09-16).
# Every binary lands in a new directory under $ROOT (never over an existing
# one); each target keeps its exact .command, build log and a source copy.
#
# Inputs:
#   CUDA 13.2 toolkit (/usr/local/cuda), driver 590.48.01, OpenMPI 5.0.10rc2
#   ~/tools/libs    : pip nvidia-nccl-cu13==2.31.2 nvidia-nvshmem-cu13==3.7.2
#   ~/tools/libs345 : pip nvidia-nvshmem-cu13==3.4.5
#   NVSHMEM source headers for the internal builds: ~/Code/nvshmem (3.7.2),
#   ~/Code/nvshmem-3.4.5 (3.4.5)
#   GDRCopy 2.5.2 (c91ad9f1) in /usr/local/gdrcopy-2.5.2, gdrdrv.ko loaded
#   (make lib exes; make driver NVIDIA_SRC_DIR=/usr/src/nvidia-590.48.01/nvidia;
#    sudo make prefix=... lib_install exes_install; sudo ./insmod.sh;
#    gdrcopy_sanity: 36 tests, 31 passed, 0 failed, 5 waived)
#
#   STAGE=b1|b2|b3 ROOT=~/proce_bin scripts/proce/build_proce.sh
#   b1: gin_bench, ibgda_bench, ibgda_bench_int         (T1, T3)
#   b2: ibgda_bench_int (+used-QP kernels), ibgda_bench_int345   (T2, first attempt)
#   b4: same as b2 with the relaxed used-QP engagement bound       (T2)
#   b3: mproxy_bench with GDRCopy                       (T3)
set -euo pipefail
HERE="$(cd "$(dirname "$0")/../.." && pwd)"
ROOT=${ROOT:-$HOME/proce_bin}
STAGE=${STAGE:?b1, b2 or b3}
OUT=$ROOT/$STAGE; mkdir "$OUT"; mkdir "$OUT/source"
SRC=$HERE/Experiments
CUDA_ROOT=${CUDA_HOME:-/usr/local/cuda}
MPI_ROOT=${MPI_ROOT:-/usr/mpi/gcc/openmpi-5.0.10rc2.2605121430}
SP=${SP:-$HOME/tools/libs/lib/python3.10/site-packages/nvidia}
SP345=${SP345:-$HOME/tools/libs345/lib/python3.10/site-packages/nvidia}
NVSHMEM_SRC=${NVSHMEM_SRC:-$HOME/Code/nvshmem}            # 3.7.2 source headers
NVSHMEM345_SRC=${NVSHMEM345_SRC:-$HOME/Code/nvshmem-3.4.5}
GDRCOPY=${GDRCOPY:-/usr/local/gdrcopy-2.5.2}
common=(-O3 -std=c++17 -arch=sm_100 -ccbin g++ --expt-relaxed-constexpr -I"$CUDA_ROOT/include/cccl" -I"$MPI_ROOT/include")
mpi=(-L"$MPI_ROOT/lib" -lmpi -lcuda -lcudart -Xlinker -rpath -Xlinker "$MPI_ROOT/lib")
b() { local t=$1; shift; printf '%q ' "$CUDA_ROOT/bin/nvcc" "$@" > "$OUT/$t.command"
      (cd "$OUT" && LIBRARY_PATH=$CUDA_ROOT/targets/x86_64-linux/lib "$CUDA_ROOT/bin/nvcc" "$@" > "$t.build.log" 2>&1)
      sha256sum "$OUT/$t" > "$OUT/$t.sha256"; }
case $STAGE in
b1)
  cp "$SRC/gin_bench.cu" "$SRC/ibgda_bench.cu" "$OUT/source/"
  b gin_bench "${common[@]}" -I"$SP/nccl/include" source/gin_bench.cu -o gin_bench \
    -L"$SP/nccl/lib" -l:libnccl.so.2 "${mpi[@]}" -Xlinker -rpath -Xlinker "$SP/nccl/lib"
  b ibgda_bench "${common[@]}" -rdc=true -I"$SP/nvshmem/include" source/ibgda_bench.cu -o ibgda_bench \
    -L"$SP/nvshmem/lib" -l:libnvshmem_host.so.3 -lnvshmem_device "${mpi[@]}" -Xlinker -rpath -Xlinker "$SP/nvshmem/lib"
  b ibgda_bench_int "${common[@]}" -rdc=true -DBENCH_INTERNAL -I"$SP/nvshmem/include" -I"$NVSHMEM_SRC/src/include" \
    source/ibgda_bench.cu -o ibgda_bench_int \
    -L"$SP/nvshmem/lib" -l:libnvshmem_host.so.3 -lnvshmem_device "${mpi[@]}" -Xlinker -rpath -Xlinker "$SP/nvshmem/lib" ;;
b2|b4)
  cp "$SRC/ibgda_bench.cu" "$OUT/source/"
  b ibgda_bench_int "${common[@]}" -rdc=true -DBENCH_INTERNAL -I"$SP/nvshmem/include" -I"$NVSHMEM_SRC/src/include" \
    source/ibgda_bench.cu -o ibgda_bench_int \
    -L"$SP/nvshmem/lib" -l:libnvshmem_host.so.3 -lnvshmem_device "${mpi[@]}" -Xlinker -rpath -Xlinker "$SP/nvshmem/lib"
  b ibgda_bench_int345 "${common[@]}" -rdc=true -DBENCH_INTERNAL -I"$SP345/nvshmem/include" -I"$NVSHMEM345_SRC/src/include" \
    source/ibgda_bench.cu -o ibgda_bench_int345 \
    -L"$SP345/nvshmem/lib" -l:libnvshmem_host.so.3 -lnvshmem_device "${mpi[@]}" -Xlinker -rpath -Xlinker "$SP345/nvshmem/lib" ;;
b3)
  G=$GDRCOPY
  cp -r "$SRC/mini_proxy" "$OUT/source/"
  printf '%q ' "$CUDA_ROOT/bin/nvcc" -O2 -std=c++17 -arch=sm_100 -ccbin g++ -x cu -I. -I"$MPI_ROOT/include" \
    --expt-relaxed-constexpr -Isource/mini_proxy -I"$G/include" source/mini_proxy/mproxy_host.cpp -o mproxy_bench \
    -L"$MPI_ROOT/lib" -lmpi -libverbs -lmlx5 -lcuda -lcudart -lpthread -DMPROXY_HAVE_GDR=1 -L"$G/lib" -lgdrapi \
    -Xlinker -rpath -Xlinker "$MPI_ROOT/lib" > "$OUT/mproxy_bench.command"
  (cd "$OUT" && LIBRARY_PATH=$CUDA_ROOT/targets/x86_64-linux/lib bash "$OUT/mproxy_bench.command" > mproxy_bench.build.log 2>&1)
  sha256sum "$OUT/mproxy_bench" > "$OUT/mproxy_bench.sha256" ;;
esac
echo "built $STAGE in $OUT"
