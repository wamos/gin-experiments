# mini-proxy (E2): GPU writes descriptors into host rings, host threads post
# verbs WRs. Plain ibverbs, no DEVX, so it also builds where DEVX is absent.
#
# mini-gda moved to ../mini-gda and builds with Bazel:
#   bazel build //mini-gda:mgda_bench_o5p2d
# The shared kernel-cost headers moved to ../lib.

NVCC        ?= nvcc
ARCH        ?= sm_90a            # sm_80 for the A100 node, sm_100 for B200
# MPI_HOME: CUDA-aware OpenMPI 5.0.
MPI_HOME    ?= /usr/local/openmpi
CCBIN       ?= g++

NVCCFLAGS = -O2 -std=c++17 -arch=$(ARCH) -ccbin $(CCBIN) -x cu \
            -I. -I../lib -I$(MPI_HOME)/include --expt-relaxed-constexpr
LDFLAGS   = -L$(MPI_HOME)/lib -lmpi -libverbs -lcuda -lcudart

# MPROXY_GDR=1 builds the --compl gpu path (host publishes the completion
# counter into GPU memory through GDRCopy; needs libgdrapi (2.5 tested) and
# /dev/gdrdrv). MPROXY_GDR=0 drops the dependency; --compl gpu then aborts.
MPROXY_GDR ?= 1
MPROXY_GDRFLAGS = $(if $(filter 1,$(MPROXY_GDR)),-DMPROXY_HAVE_GDR=1 -lgdrapi,-DMPROXY_HAVE_GDR=0)

all: mproxy_bench

mproxy_bench: mini_proxy/mproxy_host.cpp mini_proxy/mproxy_device.cuh
	$(NVCC) $(NVCCFLAGS) -Imini_proxy mini_proxy/mproxy_host.cpp -o $@ \
	    $(LDFLAGS) -lpthread $(MPROXY_GDRFLAGS)

clean:
	rm -f mproxy_bench

.PHONY: all clean
