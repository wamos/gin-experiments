#!/usr/bin/env bash
# Build the existing mini-proxy GPU-ack path for GB200; no GPU execution.
set -euo pipefail
gdr_repo=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)
gdr_root=${GDRCOPY_ROOT:-/usr/local/gdrcopy-2.5.2}
gdr_cuda=${CUDA_ROOT:-/usr/local/cuda-13.0}
gdr_mpi=${MPI_ROOT:-/usr/lib/aarch64-linux-gnu/openmpi}
[[ -r "$gdr_root/include/gdrapi.h" && -r "$gdr_root/lib/libgdrapi.so.2" ]]
mkdir -p "$gdr_repo/build/gb200"
gdr_out=$(mktemp -d "$gdr_repo/build/gb200/proxy-gdrcopy-$(date -u +%Y%m%dT%H%M%SZ).XXXXXX")
mkdir -p "$gdr_out/source/mini_proxy"
cp "$gdr_repo/Experiments/mini_proxy/mproxy_host.cpp" "$gdr_repo/Experiments/mini_proxy/mproxy_device.cuh" "$gdr_out/source/mini_proxy/"
cp "$gdr_repo/Experiments/regseam.cuh" "$gdr_out/source/"
cp "$0" "$gdr_out/build-proxy-gdrcopy.sh"
unset LD_PRELOAD LD_AUDIT NVCC_PREPEND_FLAGS NVCC_APPEND_FLAGS CPATH CPLUS_INCLUDE_PATH C_INCLUDE_PATH LIBRARY_PATH
gdr_cmd=("$gdr_cuda/bin/nvcc" -O2 -std=c++17 -arch=sm_100 -ccbin /usr/bin/g++ -x cu
    --expt-relaxed-constexpr -I"$gdr_out/source" -I"$gdr_out/source/mini_proxy"
    -I"$gdr_mpi/include" -I"$gdr_root/include" -DMPROXY_HAVE_GDR=1
    "$gdr_out/source/mini_proxy/mproxy_host.cpp" -o "$gdr_out/mproxy_bench"
    -L"$gdr_mpi/lib" -L"$gdr_root/lib" -lmpi -libverbs -lmlx5 -lcuda -lcudart -lpthread -lgdrapi
    -Xlinker -rpath -Xlinker '$ORIGIN/../deps/gdrcopy/lib' -Xlinker -rpath -Xlinker "$gdr_root/lib")
printf '%q ' "${gdr_cmd[@]}" > "$gdr_out/mproxy_bench.command"
printf '\n' >> "$gdr_out/mproxy_bench.command"
"${gdr_cmd[@]}" > "$gdr_out/mproxy_bench.build.log" 2>&1
sha256sum "$gdr_out"/source/mini_proxy/* "$gdr_out/source/regseam.cuh" "$gdr_root"/include/*.h "$gdr_root/lib/libgdrapi.so.2" "$gdr_out/mproxy_bench" > "$gdr_out/SHA256SUMS"
ldd "$gdr_out/mproxy_bench" > "$gdr_out/ldd.log"
if grep -q 'not found' "$gdr_out/ldd.log"; then exit 1; fi
"$gdr_cuda/bin/cuobjdump" --dump-sass "$gdr_out/mproxy_bench" > "$gdr_out/mproxy_bench.sass"
printf '%s\n' "$gdr_out"
