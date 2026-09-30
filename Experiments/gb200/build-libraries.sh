#!/usr/bin/env bash
set -euo pipefail
SCRIPT_DIR=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
SRC=${SRC:-$(cd -- "$SCRIPT_DIR/.." && pwd)}
REPO=$(cd -- "$SCRIPT_DIR/../.." && pwd)
CUDA_ROOT=${CUDA_ROOT:-/usr/local/cuda-13.0}
MPI_ROOT=${MPI_ROOT:-/usr/lib/aarch64-linux-gnu/openmpi}
NCCL_ROOT=${NCCL_ROOT:-/tmp/erinyes-profiles/nccl-2.31.2/nvidia/nccl}
NVSHMEM_ROOT=${NVSHMEM_ROOT:-/tmp/erinyes-profiles/nvshmem-3.7.2/nvidia/nvshmem}
NVSHMEM_SOURCE=${NVSHMEM_SOURCE:-/tmp/nvshmem-source-3.7.2}
# Every build owns a new directory. Never replace an existing candidate or a
# binary that a running campaign might still execute.
if [[ -n ${OUT:-} ]]; then
    mkdir -- "$OUT"
    OUT=$(cd -- "$OUT" && pwd)
else
    mkdir -p -- "$REPO/build/gb200"
    OUT=$(mktemp -d "$REPO/build/gb200/libraries-$(date -u +%Y%m%dT%H%M%SZ).XXXXXX")
fi
printf 'GB200 library build: %s\n' "$OUT"
# Freeze the exact translation units before compiling so later workspace edits
# cannot change one target halfway through this parallel build.
mkdir -- "$OUT/source"
cp -- "$SRC/gin_bench.cu" "$SRC/ibgda_bench.cu" "$OUT/source/"
cp -- "${BASH_SOURCE[0]}" "$OUT/build-libraries.sh"
(
    cd -- "$OUT"
    sha256sum source/gin_bench.cu source/ibgda_bench.cu build-libraries.sh
) > "$OUT/sources.sha256"
# Avoid inherited compiler instrumentation/preload while preserving shell PATH.
unset NVCC_PREPEND_FLAGS NVCC_APPEND_FLAGS LD_PRELOAD
if rg -l 'erinyes|ERINYES' "$NCCL_ROOT/include" "$NVSHMEM_ROOT/include" > "$OUT/pristine-marker-check.log"; then
    echo 'Unexpected instrumentation marker in pristine includes' >&2
    exit 1
fi
sha256sum "$OUT/source/gin_bench.cu" "$OUT/source/ibgda_bench.cu" \
 "$NCCL_ROOT/lib/libnccl.so.2" "$NCCL_ROOT/lib/libnccl_device.bc" \
 "$NVSHMEM_ROOT/lib/libnvshmem_host.so.3" "$NVSHMEM_ROOT/lib/libnvshmem_device.a" \
 > "$OUT/inputs.sha256"
{
 date -u +%Y-%m-%dT%H:%M:%SZ
 hostname
 "$CUDA_ROOT/bin/nvcc" --version
 g++ --version
 printf 'SRC=%s\nNCCL_ROOT=%s\nNVSHMEM_ROOT=%s\nNVSHMEM_SOURCE=%s\nMPI_ROOT=%s\n' "$SRC" "$NCCL_ROOT" "$NVSHMEM_ROOT" "$NVSHMEM_SOURCE" "$MPI_ROOT"
} > "$OUT/build-provenance.log"
common=(-O3 -std=c++17 -arch=sm_100 -ccbin g++ --expt-relaxed-constexpr -I"$CUDA_ROOT/include/cccl" -I"$MPI_ROOT/include")
mpi=(-L"$MPI_ROOT/lib" -lmpi -lcuda -lcudart -Xlinker -rpath -Xlinker "$MPI_ROOT/lib")
build() {
 local target=$1; shift
 printf '%q ' "$CUDA_ROOT/bin/nvcc" "$@" > "$OUT/$target.command"
 printf '\n' >> "$OUT/$target.command"
 "$CUDA_ROOT/bin/nvcc" "$@" > "$OUT/$target.build.log" 2>&1
 file "$OUT/$target" >> "$OUT/$target.build.log"
 sha256sum "$OUT/$target" > "$OUT/$target.sha256"
 ldd "$OUT/$target" > "$OUT/$target.ldd.log"
}
build gin_bench "${common[@]}" -I"$NCCL_ROOT/include" \
 "$OUT/source/gin_bench.cu" -o "$OUT/gin_bench" \
 -L"$NCCL_ROOT/lib" -l:libnccl.so.2 "${mpi[@]}" \
 -Xlinker -rpath -Xlinker "$NCCL_ROOT/lib" &
gin_pid=$!
build ibgda_bench "${common[@]}" -rdc=true -I"$NVSHMEM_ROOT/include" \
 "$OUT/source/ibgda_bench.cu" -o "$OUT/ibgda_bench" \
 -L"$NVSHMEM_ROOT/lib" -l:libnvshmem_host.so.3 -lnvshmem_device "${mpi[@]}" \
 -Xlinker -rpath -Xlinker "$NVSHMEM_ROOT/lib" &
ibgda_pid=$!
build ibgda_bench_int "${common[@]}" -rdc=true -DBENCH_INTERNAL \
 -I"$NVSHMEM_ROOT/include" -I"$NVSHMEM_SOURCE/src/include" \
 "$OUT/source/ibgda_bench.cu" -o "$OUT/ibgda_bench_int" \
 -L"$NVSHMEM_ROOT/lib" -l:libnvshmem_host.so.3 -lnvshmem_device "${mpi[@]}" \
 -Xlinker -rpath -Xlinker "$NVSHMEM_ROOT/lib" &
internal_pid=$!
status=0
wait "$gin_pid" || status=1
wait "$ibgda_pid" || status=1
wait "$internal_pid" || status=1
exit "$status"
