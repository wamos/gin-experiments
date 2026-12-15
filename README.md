# GPU-Initiated Communication Experiments

Benchmarks, raw results and figure scripts for the paper *GPU-Initiated
Communication: Dissecting Down to the Bone*
([arXiv:2610.01380](https://arxiv.org/abs/2610.01380)).

The experiments measure what it costs a GPU kernel to drive an RDMA NIC: issue
and completion cost, ordering, CPU-proxy designs, message rate, the cost to
the enclosing kernel, and NIC connection scaling. Stacks: NVSHMEM IBGDA and
IBRC, NCCL GIN (GDAKI and GIN Proxy), UCCL-EP, MSCCL++, fabric-lib, and two
minimal implementations written for this study, mini-gda (GPU-initiated) and
mini-proxy (CPU proxy).

This branch keeps the code only, moving it to Bazel one component at a time.
The paper's raw results, campaign scripts, analysis and figure scripts are on
`main` (and upstream at
[ParCoreLab/Dissecting-GPU-Communication-Experiments](https://github.com/ParCoreLab/Dissecting-GPU-Communication-Experiments));
bring them back from there when needed.

## Layout

| Path | Contents |
|---|---|
| `MODULE.bazel`, `.bazelrc` | Bazel module: CUDA 12.8 (`rules_cuda`), `sm_90a` by default |
| `third_party/` | external dependencies: rdma-core, libnl, NVSHMEM headers, OpenMPI 5.0.11, GDRCopy 2.5.2 |
| `lib/` | headers shared by several benchmarks (kernel-cost instrumentation) |
| `mini-gda/` | mini-gda, built with Bazel: `core/` (the code we change), `reference/` (the paper's, unchanged) ([README](mini-gda/README.md)) |
| `mini-proxy/` | mini-proxy, built with Bazel, same split ([README](mini-proxy/README.md)) |
| `devcomm-launch-overhead/` | host cost of the TorchPass DevComm launch and copy hooks, per stage head ([README](devcomm-launch-overhead/README.md)) |
| `Experiments/` | benchmarks not yet moved to Bazel ([README](Experiments/README.md)) |
| `docs/PLATFORMS.md` | the four platforms, their setup and traps |
| `docs/NOTES.md` | data caveats: invalid cells, mode limits, host effects |

## Building

```bash
bazel build //mini-gda/... //mini-proxy/...   # Bazel 8.8.0 through bazelisk (.bazeliskrc)
```

Read [`docs/PLATFORMS.md`](docs/PLATFORMS.md) before running anything:
several platform traps produce plausible numbers from the wrong path.

## Licence

MIT, see [`LICENSE`](LICENSE). Third-party code and patches keep their own
licences, see [`THIRD_PARTY.md`](THIRD_PARTY.md).

## Citation

Please cite our paper if you use the code and data in this repo:

```bibtex
@misc{baydamirli2026gpuinitiated,
  title         = {{GPU}-Initiated Communication: Dissecting Down to the Bone},
  author        = {Baydamirli, Javid and Ismayilov, Ismayil and Oktay, Kaan and Unat, Didem},
  year          = {2026},
  eprint        = {2610.01380},
  archivePrefix = {arXiv},
  primaryClass  = {cs.DC},
  doi           = {10.48550/arXiv.2610.01380},
  url           = {https://arxiv.org/abs/2610.01380}
}
```
