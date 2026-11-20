# Third-party code

The MIT licence in [`LICENSE`](LICENSE) covers the code written for this
study. The parts below come from other projects and keep their own licences.

| Path | Origin | Licence |
|---|---|---|
| `Experiments/ibgda_bench.cu`, the `dpep_*` helpers | Ported from [DeepEP](https://github.com/deepseek-ai/DeepEP) `csrc/kernels/legacy/{utils,ibgda_device}.cuh` (commit dd758ca). DeepEP's `ibgda_device.cuh` is derived from NVSHMEM. | DeepEP: MIT. The NVSHMEM-derived parts remain under the [NVSHMEM licence](https://docs.nvidia.com/nvshmem/api/sla.html) and are not MIT-licensed. This software contains source code provided by NVIDIA Corporation. |
| `Experiments/ibgda_bench.cu`, `aq_put` and `aq_put_warp` | Adapted from NVSHMEM's `ibgda_rma_thread` | [NVSHMEM licence](https://docs.nvidia.com/nvshmem/api/sla.html); not MIT-licensed |
| `mini-gda/mlx5_defs.h`, the `DEVX_SET` macro family | Adapted from [rdma-core](https://github.com/linux-rdma/rdma-core) `providers/mlx5/mlx5dv.h` | GPL-2.0 or Linux-OpenIB (BSD) |
| `Experiments/mscclpp-constref.patch` | Patch to [MSCCL++](https://github.com/microsoft/mscclpp) | MIT |
| `Experiments/gb200/ucclep/*.patch` | Patches to [UCCL](https://github.com/uccl-project/uccl) | Apache-2.0 |
| `results/gb200/20260914-gdaki-investigation/builds/nccl-2.31.2-original-headers.tar.gz`, `results/gb200/**/header.diff` | Headers from [NCCL](https://github.com/NVIDIA/nccl) 2.31.2 and diffs against them | Apache-2.0, BSD-3-Clause, or GPL-2.0/BSD-2-Clause/Apache-2.0, as marked in each file |
| `results/gb200/20260913-gdrcopy-install/bundle-LICENSE` and the files it covers | [GDRCopy](https://github.com/NVIDIA/gdrcopy) 2.5.2 install bundle | MIT |

The `source.diff` records under `results/gb200/` contain the same
`ibgda_bench.cu` code and carry the same licences.

mini-gda (`mini-gda/reference/mgda_*`, and the slimmed copy in `mini-gda/core/`) is written for this study. It follows the
queue and doorbell layouts of rdma-core, NVSHMEM and DOCA GPUNetIO and cites
the source of each step in its comments.

Not included:

- GDRCopy's user-space library. Bazel fetches the v2.5.2 source release at build time
  (`third_party/gdrcopy`, MIT) and links it into the mini-proxy binaries.
- NVIDIA's mlx5 PRM headers (`mlx5_ifc.h`, `mlx5_prm.h`). Bazel fetches them
  from the NVSHMEM v3.7.2 source release at build time (`third_party/nvshmem`).
- The source of NVSHMEM, NCCL, DeepEP, UCCL-EP, MSCCL++ and fabric-lib
  (pplx-garden). The benchmarks build against a separate checkout of each.
- Disassembly of NVSHMEM device code. The kernel-cost campaigns keep resource
  usage (`*.res.txt`) and the code-generation gates, but not the SASS of
  NVSHMEM builds.
