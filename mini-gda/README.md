# mini-gda

Two builds of the same idea: a GPU thread drives an mlx5 RC QP directly.

| Part | Files | Bazel target | Purpose |
|---|---|---|---|
| **Core** | `core/`: `mgda_qp.cuh`, `mgda_kernels.cuh`, `mgda_devx.{h,cpp}`, `mgda_main.cpp` | `//mini-gda/core:mgda` | The code we change. One RC QP, the paper's floor ordering (o5p2d), `lat` and `issue` modes, inline payload up to 8 B. |
| **Reference** | `reference/mgda_device.cuh`, `reference/mgda_host.cpp` (unchanged from upstream `8d23a84f`) | `//mini-gda:mgda_bench_*` | The paper's full mini-gda: every ordering cell, DC, message-rate and RTT kernels. Used to check a platform reproduces the paper's floor. |

`mlx5_defs.h` (DEVX accessors, mlx5 constants, PRM headers) is shared by both.

Core layout, in the order a run uses it:

1. `core/mgda_devx.cpp` (host): open the device with DEVX, allocate PD and UAR, map
   the UAR doorbell page into the GPU, register GPU memory as umems through
   dma-buf, create the CQ and QP with PRM commands, move the QP to RTS.
2. `core/mgda_main.cpp` (host): MPI bootstrap (swap QPN, LID, rkey, address),
   fill `mgda_qp_t`, launch the kernels, print CSV, check the target buffer.
3. `core/mgda_qp.cuh` (device): `mgda_qp_t`, WQE builders, `mgda_ring` (doorbell
   record, then 8-byte doorbell), CQE polling by owner bit.
4. `core/mgda_kernels.cuh` (device): `k_mgda_lat` and `k_mgda_issue`, with the
   reference kernels' timing points.

Acceptance for the core: on the same pair of nodes, its `lat` and `issue`
numbers match `mgda_bench_o5p2d`'s.

```bash
bazel build //mini-gda/core:mgda
mpirun -np 2 -H nodeA,nodeB ./bazel-bin/mini-gda/core/mgda --dev mlx5_0 --mode lat --bytes 8 --inline on
```

The paper's campaign scripts under `scripts/` and `results/` on `main` still
use the old `Experiments/mgda_bench_*` paths.

## Reference

About 1,000 lines of GPU-initiated RDMA with no library between the kernel and
the NIC. The host creates an mlx5 RC (or DC) QP and CQ through DEVX with all
rings in GPU memory and maps the NIC's UAR doorbell page into the GPU. A CUDA
kernel then builds WQEs, rings the doorbell with one 8-byte MMIO store, and
polls CQEs. It mirrors NVSHMEM's `ibgda_device.cuh` (segment layouts,
dbrec/doorbell sequence) so differences are attributable to what a library
adds.

Scope: RDMA WRITE only (plus ≤12 B inline), IB LID routing only (the RoCE
address path is a stub), no error recovery. `--submitters N` adds the
multi-submitter reserve/publish/doorbell-lock protocol.

**Ordering matrix.** Two compile-time knobs, one binary per cell
(`mgda_bench_o<D>p<P>`; table in `reference/mgda_device.cuh`):

| `MGDA_DB_ORDER` | dbrec + doorbell stores |
|---|---|
| 0 | plain stores (unsafe, hazard demonstration) |
| 1 | `__threadfence_system()` before each store |
| 2 | `st.release.sys` for both |
| 3 | `__threadfence()` + plain store (NVSHMEM default build) |
| 4 | `st.release.gpu` (NVSHMEM GPUMEM_ONLY build, DeepEP) |
| 5 | `fence.release.gpu` + `st.mmio.relaxed.sys` (DOCA GPUNetIO / GDAKI) |
| 7 | `fence.acq_rel.gpu` + plain stores |
| 8 | `__threadfence_system()` + `st.mmio.relaxed.sys` |

| `MGDA_POLL_ORDER` | CQE read |
|---|---|
| 0 | plain volatile load |
| 1 | `ld.acquire.sys` |
| 2 | `ld.relaxed.gpu` + `fence.acquire.gpu` (DOCA GPUNetIO) |
| 3 | volatile load + `fence.acq_rel.cta` (NVSHMEM) |

The paper's mini-gda floor is **o5p2d**: `o5p2` plus `-DMGDA_DBREC_PLAIN`
(plain doorbell-record store). No build writes the CQ consumer record unless
`-DMGDA_CQ_DBREC_STORE` is set. `o0p0` is an unsafe diagnostic.

**Build.**

Bazel, from the repository root (CUDA 12.8 and `sm_90a` by default; see `../.bazelrc`):

```bash
bazel build //mini-gda:mgda_bench_o5p2d     # paper floor
bazel build //mini-gda:matrix               # mgda_bench_o<D>p<P> default matrix
bazel build //mini-gda/...                  # core, matrix, floor, f0/f1/f2
bazel build //mini-gda/... --@rules_cuda//cuda:archs=sm_80   # A100
```

Dependencies (all fetched and built by Bazel):

| Dependency | Source |
|---|---|
| CUDA 12.8 (nvcc, cudart) | NVIDIA public redist through `rules_cuda` |
| `infiniband/verbs.h`, `mlx5dv.h` | rdma-core v53.1 built from source; linked as interfaces only, so the binary loads the host's `libibverbs` and `libmlx5` at run time |
| `vendor/mlx5_ifc.h`, `vendor/mlx5_prm.h` | NVSHMEM v3.7.2 source (replaces `make vendor`) |
| MPI | OpenMPI 5.0.11 built from source (`third_party/openmpi`, bundled PMIx, PRRTE, hwloc, libevent); only used to exchange QP info at startup. On a host, copy the install tree and set `LD_LIBRARY_PATH=<install>/lib` and `OPAL_PREFIX=<install>` |
| Kernel-cost headers | `//lib:kernel_cost` |

Run-time prerequisites: DEVX-capable rdma-core, GPU memory registration
through dma-buf, and permission to map the UAR into the GPU
(`PeerMappingOverride=1` or root, see `../docs/PLATFORMS.md`). Legacy
variants `mgda_bench_f0`/`f1`/`f2` (`MGDA_FENCE`) are also built; the paper
uses the matrix binaries.

**Usage.**

```bash
srun --mpi=pmix -N2 --ntasks-per-node=1 ./mgda_bench_o5p2d \
     --dev mlx5_0 --uar bf --mode lat --bytes 8 --inline on --iters 20000
```

| Flag | Values | Meaning |
|---|---|---|
| `--mode` | `lat` / `issue` / `msgrate` / `seam` | put+CQE latency / WQE+doorbell only / rate / kernel-cost seam |
| `--uar` | `bf` / `nc` | write-combining vs non-cached UAR |
| `--sq-loc` | `gpu` / `host` | placement of SQ, CQ and dbrecs |
| `--bytes`, `--iters`, `--posts` | int | payload, latency iterations, posts per QP |
| `--batch` | ≥1 | WQEs per doorbell |
| `--qps` | 1..64 | QPs (one CTA each in msgrate) |
| `--inline` | `on` / `off` | inline payload (≤12 B) |
| `--stages` | `on` / `off` | per-stage timestamps (WQE / doorbell / CQE) |
| `--transport`, `--dcts` | `rc` / `dc`, K | DC: DCIs on the initiator, K DCTs on the target |
| `--submitters` | 1..1024 | threads per CTA sharing one QP |
| `--rr` | `on` / `off` | one thread round-robins over `--qps` QPs |

Output is CSV on stdout; `sm_mhz` is the SM clock the timed region ran at.
A hung QP is recovered by killing the job; check `ibv_devinfo` and the
`req_cqe_error` counter afterwards. Never run `o0p0` next to other jobs on the
same HCA.
