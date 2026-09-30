#!/usr/bin/env bash
# Seam binaries with the v2 harness (-DSEAM_V2, sec432/seamv2.cuh), every
# implementation for sm_90.
#   ./build_sec432.sh [name...]          (default: all)
# name = <impl>_<flavor>_<opt>, impl in mgda mproxy 372r 372i gin231,
# flavor inst (full instrumentation, as in r2_seam) | lean (-DSEAM_LEAN), opt O3 | O2.
# Minimal paths build at -O3 in both flavors plus -O2 instrumented controls
# (the r2_seam flags); library callers keep -O3 and their packaging (-rdc for
# 372r, device inlining for 372i, header-only GDAKI for gin231).
# Output: sec432/bin/seam2_<name>, build_<name>.log, commands.txt, MD5SUMS.
# Paths: CUDA_HOME, MPI, NV372 (NVSHMEM 3.7.2 tree with build/ and
# build-inline/), NCCL (NCCL 2.31.2 tree with build/).
set -u
cd "$(dirname "$0")/.."
CUDA_HOME=${CUDA_HOME:-/usr/local/cuda}
MPI=${MPI:-/usr/local/openmpi}
NV372=${NV372:-$HOME/Code/nvshmem-3.7.2}
NCCL=${NCCL:-$HOME/Code/nccl-2.31.2}
ARCH=${ARCH:-sm_90}
export PATH=$CUDA_HOME/bin:$PATH
BIN=sec432/bin
mkdir -p $BIN
ALL="mgda_inst_O3 mgda_lean_O3 mgda_inst_O2 mproxy_inst_O3 mproxy_lean_O3 mproxy_inst_O2 372r_inst_O3 372r_lean_O3 372i_inst_O3 372i_lean_O3 gin231_inst_O3 gin231_lean_O3"
NAMES=${*:-$ALL}

cmd_for() {  # name -> command line
    local name=$1 impl flavor opt
    IFS=_ read -r impl flavor opt <<< "$name"
    local fl="-DSEAM_V2 '-DSEAM_OPT_TAG=\"$opt\"'"
    [[ $flavor == lean ]] && fl="$fl -DSEAM_LEAN"
    local o="-O${opt#O}"
    local out=$BIN/seam2_$name
    case $impl in
      mgda)
        echo "nvcc $o -std=c++17 -arch=$ARCH -ccbin g++ -x cu -I. -I$MPI/include --expt-relaxed-constexpr -Xptxas -v $fl -DMGDA_DB_ORDER=5 -DMGDA_POLL_ORDER=2 -DMGDA_DBREC_PLAIN mgda_host.cpp -o $out -L$MPI/lib -lmpi -libverbs -lmlx5 -lcuda -lcudart -Xlinker -rpath -Xlinker $MPI/lib" ;;
      mproxy)
        echo "nvcc $o -std=c++17 -arch=$ARCH -ccbin g++ -x cu -I. -Imini_proxy -I$MPI/include --expt-relaxed-constexpr -Xptxas -v $fl -DMPROXY_HAVE_GDR=1 mini_proxy/mproxy_host.cpp -o $out -L$MPI/lib -lmpi -libverbs -lmlx5 -lcuda -lcudart -Xlinker -rpath -Xlinker $MPI/lib -lpthread -lgdrapi" ;;
      372r|372i)
        local B=$NV372/build; [[ $impl == 372i ]] && B=$NV372/build-inline
        echo "nvcc $o -std=c++17 -rdc=true -arch=$ARCH -ccbin g++ -Xptxas -v $fl -DIMPL_NVSHMEM '-DBUILD_TAG=\"$impl\"' -I. -I$B/src/include -I$NV372/src/include -I$MPI/include regcost_bench.cu -o $out -L$B/src/lib -lnvshmem_host -lnvshmem_device -L$MPI/lib -lmpi -lcuda -lcudart -Xlinker -rpath -Xlinker $B/src/lib -Xlinker -rpath -Xlinker $MPI/lib" ;;
      gin231)
        echo "nvcc $o -std=c++17 -arch=$ARCH -ccbin g++ -Xptxas -v --expt-relaxed-constexpr $fl -DIMPL_GIN '-DBUILD_TAG=\"gin231\"' -I. -I$NCCL/build/include -I$CUDA_HOME/include/cccl -I$MPI/include regcost_bench.cu -o $out -L$NCCL/build/lib -lnccl -L$MPI/lib -lmpi -lcuda -lcudart -Xlinker -rpath -Xlinker $NCCL/build/lib -Xlinker -rpath -Xlinker $MPI/lib" ;;
    esac
}

: > $BIN/commands.txt
pids=()
for n in $NAMES; do
    c=$(cmd_for $n)
    echo "$n: $c" >> $BIN/commands.txt
    ( eval "$c" > $BIN/build_$n.log 2>&1 && echo "   ok   $n" || echo "   FAIL $n ($BIN/build_$n.log)" ) &
    pids+=($!)
done
rc=0
for p in "${pids[@]}"; do wait $p || rc=1; done
for n in $NAMES; do [[ -x $BIN/seam2_$n ]] || { echo "missing $BIN/seam2_$n"; rc=1; }; done
(cd $BIN && md5sum seam2_* > MD5SUMS)
cat $BIN/MD5SUMS
exit $rc
