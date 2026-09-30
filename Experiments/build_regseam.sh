#!/usr/bin/env bash
# Fresh binaries for the seam experiment (regseam.cuh).
#   ./build_regseam.sh [mgda mproxy libs]
# mgda_bench_seam   mgda_host.cpp  --mode seam, o5p2d ordering (the paper's
#                   mini-gda floor: gpu-scope release fence + relaxed MMIO
#                   doorbell, weak doorbell-record store, no CQ record store)
# mproxy_bench_seam mini_proxy/mproxy_host.cpp --mode seam, GDRCopy completion
# regcost_{372r,372i,gin231} + regprim_*: build_regcost.sh (adds --mode seam)
# Architecture: SEAM_ARCH (default sm_90) for the two minimal hosts so the
# seam kernel is compiled for the same target as the library callers; the
# paper's other mini-gda/mini-proxy binaries are sm_90a (Makefile ARCH).
set -u
cd "$(dirname "$0")"
CUDA_HOME=${CUDA_HOME:-/usr/local/cuda}          # CUDA 13.0
MPI=${MPI:-/usr/local/openmpi}                  # CUDA-aware OpenMPI 5.0
SEAM_ARCH=${SEAM_ARCH:-sm_90}
export PATH=$CUDA_HOME/bin:$PATH
NVCCFLAGS="-O2 -std=c++17 -arch=$SEAM_ARCH -ccbin g++ -x cu -I. -I$MPI/include --expt-relaxed-constexpr -Xptxas -v"
LDFLAGS="-L$MPI/lib -lmpi -libverbs -lmlx5 -lcuda -lcudart -Xlinker -rpath -Xlinker $MPI/lib"
rc=0
for leg in ${*:-mgda mproxy libs}; do
  case $leg in
    mgda)
      echo "== mgda_bench_seam ($SEAM_ARCH, o5p2d)"
      nvcc $NVCCFLAGS -DMGDA_DB_ORDER=5 -DMGDA_POLL_ORDER=2 -DMGDA_DBREC_PLAIN \
          mgda_host.cpp -o mgda_bench_seam $LDFLAGS > build_mgda_seam.log 2>&1 \
          && echo "   ok" || { echo "   FAIL (build_mgda_seam.log)"; rc=1; } ;;
    mproxy)
      echo "== mproxy_bench_seam ($SEAM_ARCH, gdrcopy)"
      nvcc $NVCCFLAGS -Imini_proxy -DMPROXY_HAVE_GDR=1 mini_proxy/mproxy_host.cpp \
          -o mproxy_bench_seam $LDFLAGS -lpthread -lgdrapi > build_mproxy_seam.log 2>&1 \
          && echo "   ok" || { echo "   FAIL (build_mproxy_seam.log)"; rc=1; } ;;
    libs)
      echo "== regcost legs 372r 372i gin231 (build_regcost.sh)"
      ./build_regcost.sh 372r 372i gin231 || rc=1 ;;
  esac
done
for b in mgda_bench_seam mproxy_bench_seam regcost_372r regcost_372i regcost_gin231; do
  [[ -x $b ]] && echo "$(md5sum $b | cut -c1-12)  $(stat -c %y $b | cut -c1-19)  $b"
done
exit $rc
