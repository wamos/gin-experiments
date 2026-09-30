#!/usr/bin/env bash
# Rebuild the minimal GB200 mechanisms without executing any GPU workload.
# Each invocation creates a new directory; staged/runtime binaries are untouched.
# Optional overrides: GB200_OUT (must not exist), CUDA_ROOT, MPI_ROOT,
# NVSHMEM_SOURCE, GB200_CXX. No inherited compiler flags are accepted.
set -euo pipefail

gb200_script_dir=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
gb200_repo=$(cd -- "$gb200_script_dir/../.." && pwd)
gb200_src="$gb200_repo/Experiments"
gb200_cuda=${CUDA_ROOT:-/usr/local/cuda-13.0}
gb200_mpi=${MPI_ROOT:-/usr/lib/$(uname -m)-linux-gnu/openmpi}
gb200_nvshmem=${NVSHMEM_SOURCE:-/tmp/nvshmem-source-3.7.2}
gb200_cxx=${GB200_CXX:-/usr/bin/g++}

# Remove inherited instrumentation, compiler search-path overrides and preload.
# Save names only: arbitrary environment values may contain credentials.
gb200_unset=()
while IFS= read -r gb200_var; do
    case "$gb200_var" in
        NVCC_*|ERINYES_*|LD_PRELOAD|LD_AUDIT|LD_LIBRARY_PATH|CC|CXX|CFLAGS|CXXFLAGS|CPPFLAGS|LDFLAGS|CPATH|C_INCLUDE_PATH|CPLUS_INCLUDE_PATH|LIBRARY_PATH|COMPILER_PATH|GCC_EXEC_PREFIX)
            gb200_unset+=("$gb200_var")
            unset "$gb200_var"
            ;;
    esac
done < <(compgen -e)

for gb200_tool in "$gb200_cuda/bin/nvcc" "$gb200_cuda/bin/cuobjdump" "$gb200_cxx"; do
    if [[ ! -x "$gb200_tool" ]]; then
        printf 'Missing compiler/tool: %s\n' "$gb200_tool" >&2
        exit 2
    fi
done
if [[ ! -r "$gb200_mpi/include/mpi.h" ]]; then
    printf 'Missing MPI headers under %s; set MPI_ROOT.\n' "$gb200_mpi" >&2
    exit 2
fi

# Pinned NVSHMEM v3.7.2-0 mailbox headers. Prefer an available source checkout;
# otherwise verify and use the repository's vendor copies. Never rewrite them.
gb200_vendor="$gb200_src/vendor"
if [[ -d "$gb200_nvshmem/src/modules/transport/common" ]]; then
    gb200_vendor="$gb200_nvshmem/src/modules/transport/common"
fi
for gb200_header in mlx5_ifc.h mlx5_prm.h; do
    case "$gb200_header" in
        mlx5_ifc.h) gb200_expected=5d6044a0e4e2a35c14d60c784120b45eb2787c3908f22bf407e666c35fceffaa ;;
        mlx5_prm.h) gb200_expected=c50f8c7f5ba33b558dc447eccc4c8b416b65c63ed5a6af1c42bed6fcc91f85de ;;
    esac
    if [[ ! -r "$gb200_vendor/$gb200_header" ]]; then
        printf 'Missing NVSHMEM 3.7.2 header: %s\n' "$gb200_vendor/$gb200_header" >&2
        exit 2
    fi
    read -r gb200_actual _ < <(sha256sum "$gb200_vendor/$gb200_header")
    if [[ "$gb200_actual" != "$gb200_expected" ]]; then
        printf 'NVSHMEM 3.7.2 header hash mismatch: %s\n' "$gb200_vendor/$gb200_header" >&2
        exit 2
    fi
done

if [[ -n ${GB200_OUT:-} ]]; then
    # Deliberately fail on an existing directory, even if it appears empty.
    mkdir -- "$GB200_OUT"
    gb200_out=$(cd -- "$GB200_OUT" && pwd)
else
    mkdir -p -- "$gb200_repo/build/gb200"
    gb200_out=$(mktemp -d "$gb200_repo/build/gb200/minimal-$(date -u +%Y%m%dT%H%M%SZ).XXXXXX")
fi
printf 'GB200 minimal build: %s\n' "$gb200_out"
printf 'incomplete\n' > "$gb200_out/status"
trap 'gb200_status=$?; if (( gb200_status != 0 )); then printf "failed exit=%s\n" "$gb200_status" > "$gb200_out/status"; fi' EXIT

mkdir -p -- "$gb200_out/source/mini_proxy" "$gb200_out/source/vendor"
for gb200_file in mgda_host.cpp mgda_device.cuh mlx5_defs.h regseam.cuh; do
    cp -- "$gb200_src/$gb200_file" "$gb200_out/source/$gb200_file"
done
cp -- "$gb200_src/mini_proxy/mproxy_host.cpp" "$gb200_src/mini_proxy/mproxy_device.cuh" "$gb200_out/source/mini_proxy/"
cp -- "$gb200_vendor/mlx5_ifc.h" "$gb200_vendor/mlx5_prm.h" "$gb200_out/source/vendor/"
cp -- "${BASH_SOURCE[0]}" "$gb200_out/build-minimal.sh"
(
    cd -- "$gb200_out"
    sha256sum source/*.cpp source/*.cuh source/*.h source/mini_proxy/* source/vendor/* build-minimal.sh
) > "$gb200_out/sources.sha256"
printf '%s\n' "${gb200_unset[@]}" > "$gb200_out/unset-environment-names.log"
{
    date -u +%Y-%m-%dT%H:%M:%SZ
    uname -a
    printf 'repo=%s\nsource_snapshot=%s\nCUDA_ROOT=%s\nMPI_ROOT=%s\nCXX=%s\n' \
        "$gb200_repo" "$gb200_out/source" "$gb200_cuda" "$gb200_mpi" "$gb200_cxx"
    printf 'nvshmem_headers=%s\nnvshmem_version=v3.7.2-0\n' "$gb200_vendor"
    printf 'nvshmem_source_url=https://github.com/NVIDIA/nvshmem/tree/v3.7.2-0\n'
    git -C "$gb200_repo" rev-parse HEAD
    git -C "$gb200_repo" status --short
    "$gb200_cuda/bin/nvcc" --version
    "$gb200_cuda/bin/ptxas" --version
    "$gb200_cuda/bin/cuobjdump" --version
    "$gb200_cxx" --version
    "$gb200_cxx" -dumpmachine
    printf 'GDRCopy=disabled (MPROXY_HAVE_GDR=0)\nGPU_execution=none\narchitecture=sm_100\n'
} > "$gb200_out/provenance.log" 2>&1

gb200_compilers=("$gb200_cuda/bin/nvcc" "$gb200_cuda/bin/ptxas" "$gb200_cuda/bin/cuobjdump" "$gb200_cxx")
for gb200_tool in "$gb200_cuda/bin/cudafe++" "$gb200_cuda/nvvm/bin/cicc" "$gb200_cuda/bin/fatbinary" "$gb200_cuda/bin/nvlink"; do
    [[ ! -f "$gb200_tool" ]] || gb200_compilers+=("$gb200_tool")
done
gb200_cc1plus=$("$gb200_cxx" -print-prog-name=cc1plus)
[[ ! -f "$gb200_cc1plus" ]] || gb200_compilers+=("$gb200_cc1plus")
sha256sum "${gb200_compilers[@]}" > "$gb200_out/compilers.sha256"
sha256sum "$gb200_cuda/include/cuda.h" "$gb200_cuda/include/cuda_runtime.h" \
    "$gb200_cuda/include/cuda_runtime_api.h" "$gb200_cuda/include/driver_types.h" \
    "$gb200_mpi/include/mpi.h" > "$gb200_out/api-headers.sha256"

# Match the -O2 flags of Experiments/Makefile; tags encode both orders.
# o5p2d alone defines DBREC_PLAIN; o5p2 retains ordered MMIO for both stores.
gb200_common=(-O2 -std=c++17 -arch=sm_100 -ccbin "$gb200_cxx" -x cu \
    -I"$gb200_out/source" -I"$gb200_mpi/include" --expt-relaxed-constexpr)
gb200_link=(-L"$gb200_mpi/lib" -lmpi -libverbs -lmlx5 -lcuda -lcudart)

gb200_build() {
    local target=$1
    shift
    local cmd=("$gb200_cuda/bin/nvcc" "${gb200_common[@]}" "$@" -o "$gb200_out/$target" "${gb200_link[@]}")
    printf '%q ' "${cmd[@]}" > "$gb200_out/$target.command"
    printf '\n' >> "$gb200_out/$target.command"
    "${cmd[@]}" > "$gb200_out/$target.build.log" 2>&1
    sha256sum "$gb200_out/$target" > "$gb200_out/$target.sha256"
    file "$gb200_out/$target" > "$gb200_out/$target.file.log"
    ldd "$gb200_out/$target" > "$gb200_out/$target.ldd.log"
    "$gb200_cuda/bin/cuobjdump" --dump-sass "$gb200_out/$target" > "$gb200_out/$target.sass" 2> "$gb200_out/$target.sass.log"
    "$gb200_cuda/bin/cuobjdump" --dump-ptx "$gb200_out/$target" > "$gb200_out/$target.ptx" 2> "$gb200_out/$target.ptx.log"
    "$gb200_cuda/bin/cuobjdump" --dump-resource-usage "$gb200_out/$target" > "$gb200_out/$target.resources" 2>&1
    printf 'Built %s\n' "$target"
}

for gb200_variant in o5p2d o5p2 o4p3 o3p1 o2p1 o1p1 o0p0; do
    gb200_db=${gb200_variant:1:1}
    gb200_poll=${gb200_variant:3:1}
    gb200_defs=(-DMGDA_DB_ORDER="$gb200_db" -DMGDA_POLL_ORDER="$gb200_poll")
    [[ "$gb200_variant" != o5p2d ]] || gb200_defs+=(-DMGDA_DBREC_PLAIN=1)
    gb200_build "mgda_$gb200_variant" "${gb200_defs[@]}" "$gb200_out/source/mgda_host.cpp"
done
gb200_build mproxy_bench -I"$gb200_out/source/mini_proxy" -DMPROXY_HAVE_GDR=0 \
    "$gb200_out/source/mini_proxy/mproxy_host.cpp" -lpthread
(
    cd -- "$gb200_out"
    sha256sum mgda_o5p2d mgda_o5p2 mgda_o4p3 mgda_o3p1 mgda_o2p1 mgda_o1p1 mgda_o0p0 mproxy_bench
) > "$gb200_out/binaries.sha256"
# Inspection aid only: instruction presence does not validate NIC ordering/protocol.
rg -n 'Function :|STG?.*(MMIO|SYS|GPU)|LDG?.*(SYS|GPU)|MEMBAR|FENCE|CCTL' \
    "$gb200_out"/*.sass > "$gb200_out/ordering-instructions.log" || true
printf 'complete\n' > "$gb200_out/status"
printf 'Build complete; binaries and provenance: %s\n' "$gb200_out"
