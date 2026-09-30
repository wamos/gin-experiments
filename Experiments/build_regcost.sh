#!/usr/bin/env bash
# Build the regcost/regprim binaries for every implementation leg.
#   ./build_regcost.sh [leg...]     legs: 372r 372i 372p mgda dep345 gin231
# Each nvcc run captures -Xptxas -v output (the per-TU view; the linked-binary
# numbers come from capture_static.sh) into build_<binary>.log next to the
# binary. Binary naming: regcost_<tag> / regprim_<tag>, tag = version+variant
# per repo convention.
set -u
cd "$(dirname "$0")"

# Toolchain and library trees (override from the environment): CUDA 13.0,
# CUDA-aware OpenMPI 5.0, NVSHMEM 3.7.2 / 3.4.5 source trees with their build
# directories, NCCL 2.31.2, a DeepEP checkout.
CUDA_HOME=${CUDA_HOME:-/usr/local/cuda}
MPI=${MPI:-/usr/local/openmpi}
NV372=${NV372:-$HOME/Code/nvshmem-3.7.2}
NV345=${NV345:-$HOME/Code/nvshmem-3.4.5}
NCCL=${NCCL:-$HOME/Code/nccl-2.31.2}
DEEPEP=${DEEPEP:-$HOME/Code/DeepEP}
ARCH=${ARCH:-sm_90}
export PATH=$CUDA_HOME/bin:$PATH

LOGDIR=${LOGDIR:-.}
rc_all=0

nvshmem_leg() { # tag builddir extra_flags...
    local tag=$1 bdir=$2; shift 2
    local B=$NV372/$bdir
    for src in regcost regprim; do
        local out=${src}_${tag}
        echo "== $out"
        nvcc -O3 -std=c++17 -rdc=true -arch=$ARCH -ccbin g++ -Xptxas -v \
            -DIMPL_NVSHMEM -DBUILD_TAG="\"$tag\"" "$@" \
            -I"$B/src/include" -I"$NV372/src/include" -I"$MPI/include" \
            ${src}_bench.cu -o $out \
            -L"$B/src/lib" -lnvshmem_host -lnvshmem_device \
            -L"$MPI/lib" -lmpi -lcuda -lcudart \
            -Xlinker -rpath -Xlinker "$B/src/lib" \
            -Xlinker -rpath -Xlinker "$MPI/lib" \
            > "$LOGDIR/build_$out.log" 2>&1 \
            && echo "   ok" || { echo "   FAIL (build_$out.log)"; rc_all=1; }
    done
}

leg_372r() { nvshmem_leg 372r build; }
leg_372i() { nvshmem_leg 372i build-inline; }
leg_372p() { nvshmem_leg 372p build-p2p -DREGPRIM_NO_QPQUIET; }

leg_mgda() {
    for src in regcost regprim; do
        local out=${src}_mgda
        echo "== $out"
        nvcc -O3 -std=c++17 -arch=sm_90a -ccbin g++ -Xptxas -v \
            --expt-relaxed-constexpr -DIMPL_MGDA -DBUILD_TAG='"mgda"' \
            -I. ${src}_bench.cu -o $out -lcuda -lcudart \
            > "$LOGDIR/build_$out.log" 2>&1 \
            && echo "   ok" || { echo "   FAIL (build_$out.log)"; rc_all=1; }
    done
}

leg_dep345() {
    # DeepEP's vendored legacy device path against the NVSHMEM 3.4.5 tree,
    # regprim only. Our standard flags, not DeepEP's --register-usage-level=10:
    # the shipped-kernel anchor rows (capture_static.sh) carry DeepEP's own.
    local out=regprim_dep345
    echo "== $out"
    nvcc -O3 -std=c++17 -rdc=true -arch=$ARCH -ccbin g++ -Xptxas -v \
        --expt-relaxed-constexpr -DIMPL_DEEPEP -DBUILD_TAG='"dep345"' \
        -I"$DEEPEP/csrc/kernels/legacy" -I"$DEEPEP/csrc" \
        -I"$DEEPEP/deep_ep/include" \
        -I"$NV345/build/src/include" -I"$NV345/src/include" \
        regprim_bench.cu -o $out \
        -L"$NV345/build/src/lib" -lnvshmem_host -lnvshmem_device \
        -lcuda -lcudart \
        -Xlinker -rpath -Xlinker "$NV345/build/src/lib" \
        > "$LOGDIR/build_$out.log" 2>&1 \
        && echo "   ok" || { echo "   FAIL (build_$out.log)"; rc_all=1; }
}

leg_gin231() {
    for src in regcost regprim; do
        local out=${src}_gin231
        echo "== $out"
        nvcc -O3 -std=c++17 -arch=$ARCH -ccbin g++ -Xptxas -v \
            --expt-relaxed-constexpr -DIMPL_GIN -DBUILD_TAG='"gin231"' \
            -I"$NCCL/build/include" -I"$CUDA_HOME/include/cccl" \
            -I"$MPI/include" \
            ${src}_bench.cu -o $out \
            -L"$NCCL/build/lib" -lnccl -L"$MPI/lib" -lmpi -lcuda -lcudart \
            -Xlinker -rpath -Xlinker "$NCCL/build/lib" \
            -Xlinker -rpath -Xlinker "$MPI/lib" \
            > "$LOGDIR/build_$out.log" 2>&1 \
            && echo "   ok" || { echo "   FAIL (build_$out.log)"; rc_all=1; }
    done
}

legs=${*:-372r 372i 372p mgda dep345 gin231}
for l in $legs; do leg_$l; done
exit $rc_all
