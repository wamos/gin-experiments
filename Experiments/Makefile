# mini-gda: minimal handwritten GPU-initiated RDMA over mlx5 DEVX
#
# v2 binaries (kept):
#   mgda_bench_f0  MGDA_FENCE=0  plain stores, plain CQE load          (hazard demo)
#   mgda_bench_f1  MGDA_FENCE=1  __threadfence_system() + plain stores
#   mgda_bench_f2  MGDA_FENCE=2  st.release.sys + ld.acquire.sys       <- v2 default
#
# v3 binaries: one per (doorbell ordering, CQE-poll ordering) cell, experiment E1
#   mgda_bench_o<D>p<P>   -DMGDA_DB_ORDER=<D> -DMGDA_POLL_ORDER=<P>
#   D: 0 none | 1 threadfence_system+plain | 2 st.release.sys | 3 threadfence+plain
#      4 st.release.gpu.L1::no_allocate | 5 fence.release.gpu+st.mmio.relaxed.sys
#      6 st.mmio.release.sys (CUDA>=13.3) | 7 fence.acq_rel.gpu+plain
#      8 threadfence_system+st.mmio.relaxed.sys
#   o0p0 is the exact v2 f0 cell (no doorbell ordering AND plain CQE poll);
#   o0p1 keeps the acquire poll. The v2 "none" fence cell is o0p0, the E1
#   "none" cell is o0p1 -- they are different builds.
#   P: 0 plain | 1 ld.acquire.sys | 2 ld.relaxed.gpu+fence.acquire.gpu
#      3 plain+fence.acq_rel.cta (NVSHMEM) | 4 ld.mmio.relaxed.sys
#   See mgda_device.cuh for the attribution of each cell.
#
# Prerequisites: CUDA >= 12.x (13.3 for D=6), MLNX_OFED/rdma-core with mlx5
#                DEVX, MPI, nvidia-peermem or dma-buf, driver PeerMappingOverride=1.
#
# PRM mailbox layouts are vendored from the NVSHMEM source tree (the same
# definitions NVSHMEM's IBGDA transport uses), not re-typed here:
#   make vendor NVSHMEM_SRC=/path/to/nvshmem_src
# Fallback source: rdma-core providers/mlx5/mlx5_ifc.h (dual GPL-2.0/BSD-MIT).

NVCC        ?= nvcc
ARCH        ?= sm_90a            # sm_80 for the A100 node, sm_100 for B200
# Generic defaults; override on the command line or in the environment.
# NVSHMEM_SRC: NVSHMEM source tree (for `make vendor`); MPI_HOME: CUDA-aware
# OpenMPI 5.0.
NVSHMEM_SRC ?= $(HOME)/Code/nvshmem
MPI_HOME    ?= /usr/local/openmpi
CCBIN       ?= g++

NVCCFLAGS = -O2 -std=c++17 -arch=$(ARCH) -ccbin $(CCBIN) -x cu \
            -I. -I$(MPI_HOME)/include --expt-relaxed-constexpr
LDFLAGS   = -L$(MPI_HOME)/lib -lmpi -libverbs -lmlx5 -lcuda -lcudart

SRCS = mgda_host.cpp mgda_device.cuh mlx5_defs.h vendor/mlx5_ifc.h vendor/mlx5_prm.h

# E1 default matrix: every DB ordering at POLL 1, plus the two library poll
# variants at the two library DB orderings. Add cells on the command line:
#   make mgda_bench_o6p1
DB_ORDERS   ?= 0 1 2 3 4 5 7 8
MATRIX      := $(foreach d,$(DB_ORDERS),mgda_bench_o$(d)p1) \
               mgda_bench_o3p3 mgda_bench_o4p3 mgda_bench_o5p2 mgda_bench_o4p2 \
               mgda_bench_o2p0 mgda_bench_o0p0

all: vendor mgda_bench_f0 mgda_bench_f1 mgda_bench_f2

matrix: vendor $(MATRIX)

vendor: vendor/mlx5_ifc.h vendor/mlx5_prm.h

vendor/mlx5_prm.h:
	@mkdir -p vendor
	@cp $(NVSHMEM_SRC)/src/modules/transport/common/mlx5_prm.h vendor/ || \
	    { echo "ERROR: mlx5_prm.h not found (needed for cqc/create_cq_in)"; exit 1; }

vendor/mlx5_ifc.h:
	@mkdir -p vendor
	@if [ -f $(NVSHMEM_SRC)/src/modules/transport/common/mlx5_ifc.h ]; then \
	    cp $(NVSHMEM_SRC)/src/modules/transport/common/mlx5_ifc.h vendor/; \
	    echo "vendored mlx5_ifc.h from NVSHMEM source tree"; \
	else \
	    echo "ERROR: $(NVSHMEM_SRC)/src/modules/transport/common/mlx5_ifc.h not found."; \
	    echo "Set NVSHMEM_SRC=... or vendor rdma-core providers/mlx5/mlx5_ifc.h manually"; \
	    echo "into vendor/mlx5_ifc.h (the path may differ between NVSHMEM versions)."; \
	    exit 1; \
	fi

mgda_bench_f%: $(SRCS)
	$(NVCC) $(NVCCFLAGS) -DMGDA_FENCE=$* mgda_host.cpp -o $@ $(LDFLAGS)

# The paper's mini-gda floor: o5p2 with a plain doorbell-record store.
mgda_bench_o5p2d: $(SRCS)
	$(NVCC) $(NVCCFLAGS) -DMGDA_DB_ORDER=5 -DMGDA_POLL_ORDER=2 -DMGDA_DBREC_PLAIN \
	    mgda_host.cpp -o $@ $(LDFLAGS)

# stem is "<D>p<P>", e.g. 3p1
mgda_bench_o%: $(SRCS)
	$(NVCC) $(NVCCFLAGS) -DMGDA_DB_ORDER=$(word 1,$(subst p, ,$*)) \
	    -DMGDA_POLL_ORDER=$(word 2,$(subst p, ,$*)) mgda_host.cpp -o $@ $(LDFLAGS)

# Stage-dependency probe: same ordering cell, plus a dbrec load between the
# doorbell store and the t_db stage timestamp. Stem is "<DEP>_o<D>p<P>":
#   make mgda_bench_sdep1_o2p1 mgda_bench_sdep2_o2p1
mgda_bench_sdep%: $(SRCS)
	$(NVCC) $(NVCCFLAGS) -DMGDA_STAGE_DEP=$(word 1,$(subst _o, ,$*)) \
	    -DMGDA_DB_ORDER=$(word 1,$(subst p, ,$(word 2,$(subst _o, ,$*)))) \
	    -DMGDA_POLL_ORDER=$(word 2,$(subst p, ,$(word 2,$(subst _o, ,$*)))) \
	    mgda_host.cpp -o $@ $(LDFLAGS)

# mini-proxy (E2): GPU writes descriptors into host rings, host threads post
# verbs WRs. Plain ibverbs, no DEVX, so it also builds where DEVX is absent.
# MPROXY_GDR=1 builds the --compl gpu path (host publishes the completion
# counter into GPU memory through GDRCopy; needs libgdrapi (2.5 tested) and
# /dev/gdrdrv). MPROXY_GDR=0 drops the dependency; --compl gpu then aborts.
MPROXY_GDR ?= 1
MPROXY_GDRFLAGS = $(if $(filter 1,$(MPROXY_GDR)),-DMPROXY_HAVE_GDR=1 -lgdrapi,-DMPROXY_HAVE_GDR=0)

mproxy_bench: mini_proxy/mproxy_host.cpp mini_proxy/mproxy_device.cuh
	$(NVCC) $(NVCCFLAGS) -Imini_proxy mini_proxy/mproxy_host.cpp -o $@ \
	    $(LDFLAGS) -lpthread $(MPROXY_GDRFLAGS)

clean:
	rm -f mgda_bench_f0 mgda_bench_f1 mgda_bench_f2 mgda_bench_o*p* mgda_bench_sdep* mproxy_bench

.PHONY: all matrix vendor clean
