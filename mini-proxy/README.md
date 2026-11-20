# mini-proxy

Two builds of the same idea: a GPU thread writes a descriptor into a host ring and a
CPU proxy thread turns it into an RDMA WRITE on plain verbs. The GPU never touches the NIC.
It is the proxy counterpart of [mini-gda](../mini-gda/README.md), and the same shape as
NCCL's GIN proxy backend, NVSHMEM IBRC, UCCL-EP and MSCCL++.

| Part | Files | Bazel target | Purpose |
|---|---|---|---|
| **Core** | `core/`: `mproxy_ring.h`, `mproxy_push.cuh`, `mproxy_kernels.cuh`, `mproxy_host.{h,cpp}`, `mproxy_main.cpp` | `//mini-proxy/core:mproxy` | The code we change. One ring, one proxy thread, one RC QP, every put signaled; `lat` and `issue` modes; pointer or inline descriptors (inline up to 8 B); completion in host memory or in GPU memory through GDRCopy. |
| **Reference** | `reference/mproxy_device.cuh`, `reference/mproxy_host.cpp` (unchanged from upstream `8d23a84f`, moved from `Experiments/mini_proxy/`) | `//mini-proxy:mproxy_bench` | The paper's full mini-proxy: R rings, T threads, WR chaining, floor knobs, `rtt`, `msgrate`, `latload`, `ack`. |

The core always runs the reference's floor settings: a plain 16 B descriptor store with
lap parity (`--push plain`), a cached `consumed` (`--consumed-cache on`) and a single
producer (`--producer single`). Its `--compl` and `--inline` options map one to one.

Core layout, in the order a run uses it:

1. `core/mproxy_host.cpp` (host): open the device, register GPU memory as a dma-buf MR (GDR),
   create the RC QP; allocate the host-pinned ring and the completion counter (host-pinned,
   or a GPU page mapped for CPU writes through GDRCopy); the proxy thread.
2. `core/mproxy_main.cpp` (host): MPI bootstrap (swap QPN, LID, rkey, address), start the
   proxy thread, launch the kernels, print CSV, check the target buffer.
3. `core/mproxy_ring.h` (both sides): the 16 B descriptor encoding and the GPU view of a ring.
4. `core/mproxy_push.cuh` (device): `mproxy_push` (one store) and `mproxy_wait` (poll `completed`).
5. `core/mproxy_kernels.cuh` (device): `k_mproxy_lat` and `k_mproxy_issue`, with the reference
   `putc` and `issue` timing points.

Acceptance for the core: on the same pair of nodes, its `lat` and `issue` numbers match
`mproxy_bench --mode putc|issue --push plain --consumed-cache on --producer single` with the
same `--compl` and `--inline`.

```bash
bazel build //mini-proxy/core:mproxy //mini-proxy:mproxy_bench
mpirun -np 2 -H nodeA,nodeB ./bazel-bin/mini-proxy/core/mproxy --dev mlx5_0 --mode lat --bytes 8 --inline on --compl gpu
```

`--compl gpu` needs the GDRCopy kernel module (`/dev/gdrdrv`) on the host. GDRCopy's
user-space library (2.5.2) is built from source and linked statically (`third_party/gdrcopy`).
`--stages on` prints, per timed iteration, the GPU push and wait spans and the proxy's
seen-to-post, post-to-CQE and CQE-to-publish spans; GPU and CPU spans use different clocks
and are not mixed.

The paper's campaign scripts under `Experiments/` (`build_regseam.sh`, `gb200/`) still use the
old `Experiments/mini_proxy/` paths.
