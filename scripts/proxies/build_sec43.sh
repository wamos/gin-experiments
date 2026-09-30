#!/usr/bin/env bash
# build_sec43.sh -- rebuild the three sec43 GPU-driven bench binaries from
# reviewed source, with recorded flags:
#
#   Experiments/gin_bench_231s      gin_bench.cu   vs NCCL 2.31.2  (GDAKI / GIN proxy)
#   Experiments/ibgda_bench_372s    ibgda_bench.cu vs NVSHMEM 3.7.2 (IBGDA / IBRC)
#   Experiments/ibgda_bench_int372s ibgda_bench.cu vs NVSHMEM 3.7.2, -DBENCH_INTERNAL
#
# The "s" suffix = SEC43 protocol build (BGREADY handshake, windowed carried
# rate, five appended CSV columns, --bg-pace-ns, --bg-both). Binary names such
# as gin_bench_231 do NOT establish that the reset fix or this protocol is
# present; this script records every nvcc command line and
# the md5sum of each output in Experiments/build_sec43.log.
#
# Recipes: README.md "Build" (gin_bench: cccl include, --expt-relaxed-constexpr,
# rpath via -Xlinker) and Experiments/build_regcost.sh nvshmem_leg (372 flags:
# -rdc=true, both include trees, rpath for the NVSHMEM and MPI libs).
# Login-node build only; no srun, no GPU.
set -uo pipefail
HERE="$(cd "$(dirname "$0")/../.." && pwd)"
EXP="$HERE/Experiments"
LOG="$EXP/build_sec43.log"

CUDA_HOME=${CUDA_HOME:-/usr/local/cuda}
MPI=${MPI:-/opt/openmpi}
NCCL=${NCCL:-$HOME/Code/nccl-2.31.2}
NV372=${NV372:-$HOME/Code/nvshmem-3.7.2}
ARCH=${ARCH:-sm_90}
export PATH=$CUDA_HOME/bin:$PATH
export CUDA_HOME

# Toolchain modules (README): harmless if already loaded / no module system.
if command -v module >/dev/null 2>&1; then
    module load lib/cuda/13.0 comp/gcc/12.3.0 lib/openmpi/5.0.10-cuda-13.0 >/dev/null 2>&1 || true
fi

die() { echo "build_sec43: $*" >&2; exit 1; }
[[ -d "$NCCL/build/include/nccl_device" ]] || die "missing $NCCL/build/include/nccl_device (NCCL 2.31.2 device API headers)"
[[ -f "$NCCL/build/lib/libnccl.so" ]]      || die "missing $NCCL/build/lib/libnccl.so"
[[ -f "$NV372/build/src/lib/libnvshmem_host.so" ]] || die "missing $NV372/build/src/lib/libnvshmem_host.so"
[[ -d "$NV372/src/include" ]]              || die "missing $NV372/src/include (needed by -DBENCH_INTERNAL)"
[[ -f "$MPI/include/mpi.h" ]]              || die "missing $MPI/include/mpi.h"
[[ -d "$CUDA_HOME/include/cccl" ]]         || die "missing $CUDA_HOME/include/cccl (CUDA 13 libcu++ for gin_bench)"
command -v nvcc >/dev/null || die "nvcc not on PATH"

{
    echo "# build_sec43.sh $(date -u +%Y-%m-%dT%H:%M:%SZ) host=$(hostname) user=$(id -un)"
    echo "# nvcc: $(nvcc --version | tail -1)"
    echo "# g++:  $(g++ --version | head -1)"
    echo "# CUDA_HOME=$CUDA_HOME MPI=$MPI NCCL=$NCCL NV372=$NV372 ARCH=$ARCH"
    for t in "$NCCL" "$NV372"; do
        echo "# tree $t: $(git -C "$t" describe --tags --always --dirty 2>/dev/null || echo 'no git')"
    done
    echo "# sources:"
    md5sum "$EXP/gin_bench.cu" "$EXP/ibgda_bench.cu" | sed 's/^/#   /'
} > "$LOG"

rc_all=0
# run <out> <nvcc args...>: log the exact command line + compiler output, then md5.
run() {
    local out=$1; shift
    echo "== $out"
    {
        echo
        echo "## $out"
        printf '%q ' nvcc "$@"; echo
    } >> "$LOG"
    if nvcc "$@" >> "$LOG" 2>&1; then
        echo "   ok"
    else
        echo "   FAIL (see $LOG)"; rc_all=1
    fi
}

cd "$EXP" || die "cd $EXP"

# --- gin_bench_231s: README gin_bench recipe with NCCL=nccl-2.31.2 ----------
run gin_bench_231s \
    -O3 -std=c++17 -arch=$ARCH -ccbin g++ --expt-relaxed-constexpr \
    -I"$NCCL/build/include" -I"$CUDA_HOME/include/cccl" -I"$MPI/include" \
    gin_bench.cu -o gin_bench_231s \
    -L"$NCCL/build/lib" -lnccl -L"$MPI/lib" -lmpi -lcuda -lcudart \
    -Xlinker -rpath -Xlinker "$NCCL/build/lib" \
    -Xlinker -rpath -Xlinker "$MPI/lib"

# --- ibgda_bench_372s / _int372s: build_regcost.sh nvshmem_leg flags ---------
nv372() { # <out> [extra flags...]
    local out=$1; shift
    run "$out" \
        -O3 -std=c++17 -rdc=true -arch=$ARCH -ccbin g++ "$@" \
        -I"$NV372/build/src/include" -I"$NV372/src/include" -I"$MPI/include" \
        ibgda_bench.cu -o "$out" \
        -L"$NV372/build/src/lib" -lnvshmem_host -lnvshmem_device \
        -L"$MPI/lib" -lmpi -lcuda -lcudart \
        -Xlinker -rpath -Xlinker "$NV372/build/src/lib" \
        -Xlinker -rpath -Xlinker "$MPI/lib"
}
nv372 ibgda_bench_372s
nv372 ibgda_bench_int372s -DBENCH_INTERNAL

# --- verification: protocol strings present, md5sums recorded ----------------
check() { # <bin> <needle>...
    local bin=$1; shift
    [[ -x "$bin" ]] || { echo "   MISSING $bin"; rc_all=1; return; }
    local n
    for n in "$@"; do
        # grep without -q: it must consume the whole stream, or strings dies
        # of SIGPIPE and pipefail fails the check spuriously.
        if strings "$bin" | grep -F -- "$n" >/dev/null; then echo "   $bin has '$n'"
        else echo "   $bin LACKS '$n'"; rc_all=1; fi
    done
}
echo "== verify"
check gin_bench_231s      --buggy-reset BGREADY "[bench] GEOM" bg_win_mmps --bg-pace-ns
check ibgda_bench_372s    BGREADY "[bench] GEOM" bg_win_mmps --bg-pace-ns --bg-both
check ibgda_bench_int372s BGREADY "[bench] GEOM" bg_win_mmps --bg-pace-ns --bg-both internal_vlat

echo "== md5sums"
{
    echo
    echo "## outputs"
    md5sum gin_bench_231s ibgda_bench_372s ibgda_bench_int372s 2>&1
    echo "## rc=$rc_all"
} | tee -a "$LOG"
exit $rc_all
