# Platforms

Four platforms, named as in the paper. Each section lists the facts and the
traps that silently produce wrong numbers. Data caveats are in
[`NOTES.md`](NOTES.md).

| Name | Hosts | Nodes × GPUs, CPU | NICs / node, fabric | Driver / CUDA | NVSHMEM | NCCL | Launcher |
|---|---|---|---|---|---|---|---|
| P-IB | kolyoz (TRUBA) | 4 × 4 H200, Xeon 6548Y+ | 4× CX-7, 200 Gb/s IB | 580.95 / 13.0 | 3.4.5, 3.7.2 | 2.30.7, 2.31.2 | Slurm, `srun --mpi=pmix` |
| P-RoCE | fal-b200-a/b (GCP A4) | 2 × 8 B200, Xeon 8581C | 8× CX-7, 400 Gb/s RoCE v2 | 590.48 / 13.2 | 3.7.2 | 2.31.2 | root `mpirun` |
| P-H100 | MareNostrum 5 (BSC) | 100 × 4 H100, Xeon 8460Y+ | 4× CX-7, 200 Gb/s IB | 595.71 / 12.6 | 3.4.5, 3.7.2 | — | Slurm, `sbatch` |
| P-GB200 | cmp-gpu-001a/b | 2 × 1 GB200, Grace | 1× CX-7, 400 Gb/s IB | 580.159 / 13.0 | 3.7.2 | 2.31.2 | `mpirun` |

The table matches the paper's platform table. The sections below add the
details and traps.

## P-IB (kolyoz)

- CUDA 13.0, gcc 12.3, OpenMPI 5.0.10, MLNX_OFED 24.07, driver 580.95.05.
  `module load lib/cuda/13.0 comp/gcc/12.3.0 lib/openmpi/5.0.10-cuda-13.0`.
- NVSHMEM 3.4.5 and 3.7.2 built from source (`env/nvshmem345_env.sh`,
  `env/nvshmem372*_env.sh`). NCCL 2.31.2 for GIN (`env/nccl231_gin_env.sh`);
  2.30.7 for the DeepEP runtime build and the earliest GIN runs.
- Only `mlx5_0/1/4/5` are InfiniBand; `mlx5_2/3` are Ethernet and down.
- Bootstrap must be `--mpi=pmix`. With `pmi2` every rank gets `npes=1` and the
  binary segfaults.
- `nvidia-peermem` is loaded but does not work: `ibv_reg_mr()` on GPU memory
  returns EFAULT. Use dma-buf (`cuMemGetHandleForAddressRange` +
  `mlx5dv_devx_umem_reg_ex` / `ibv_reg_dmabuf_mr`).
- Clock locking is denied (`nvidia-smi -lgc`). Every timed kernel reports the
  clock it ran at (`sm_mhz`, from `%clock64` against `%globaltimer`).
  Measured 1970–1980 MHz on GPU paths. CPU-proxy numbers depend on the proxy
  core's clock state (cold vs warm, see `NOTES.md`).
- `ncu` is not permitted (ERR_NVGPUCTRPERM). Occupancy is measured in-kernel.
- Pin the node pair. The same configuration differs by up to 18 % between
  pairs. Every result directory records its pair.
- Building NVSHMEM 3.4.5 under CUDA 13.0 needs
  `LIBRARY_PATH=$CUDA_HOME/targets/x86_64-linux/lib` for the device-link step.
- NVSHMEM 3.8.0-dev hangs in init with more than one PE per node. Do not use it.

## P-RoCE (fal-b200)

- Driver 590.48.01 (open kernel module), CUDA 13.2, OpenMPI 5.0.10rc2 at
  `/usr/mpi/gcc/openmpi-5.0.10rc2.2605121430`, DOCA-OFED. 2× Xeon 8581C,
  PCIe Gen5. No Slurm, no shared filesystem, no `numactl` (use `taskset`).
- Use GPUs 4–7 and NICs 4–7: one PCIe-switch quad on NUMA1, each GPU PIX to its
  NIC. NIC names differ between the nodes (`mlx5_N` vs `rocepXXXs0`), so
  `env/b200_rank_wrap.sh` takes a NIC *index* list.
- IBGDA needs root. Without it NVSHMEM falls back off the GPU-doorbell path
  and keeps reporting plausible numbers; a log with `error=800` is measuring
  the fallback. `mpirun` itself must run as root: a root rank under an
  unprivileged `mpirun` hangs in `nvshmem_init`. `env/b200_rsh_root.sh` is
  the PRRTE launch agent that does this.
- The nodes must have distinct hostnames. NVSHMEM hashes only `gethostname()`
  to decide locality; with equal names it never uses the NIC (a run reported
  20.8 M msg/s with zero NIC bytes). PMIx locality breaks the same way.
- `timeout` cannot kill a root launch. `env/b200_launch_mn.sh` enforces its own
  limit. Never `pkill -f` a bare name as root on a shared machine.
- `NVSHMEM_DISABLE_P2P=1` alone does not force NIC traffic between PEs on one
  node with the 3.7.2 source build. The September single-node campaign
  (`results/proce`, `env/proce_env.sh`) uses the released 3.7.2 / NCCL 2.31.2
  wheels with P2P, SHM, NVLS and MNNVL disabled and one GPU + NIC per PE;
  the packet counters recorded with each stamp confirm the traffic on both NICs.
- NVSHMEM 3.4.5 rejects HCAs not named `mlx5*`, so it cannot run on node b.
- mini-gda does not run here: its RoCE address path is a stub.
- Clock locking works (`sudo nvidia-smi -lgc`).
- RoCE GID index 3 (IPv4-mapped v2).

## P-H100 (MareNostrum 5)

- Driver 595.71, CUDA 12.6, OpenMPI 4.1.5 + UCX 1.16.0. NVSHMEM 3.4.5
  (`env/nvshmem345_mn5.sh`); all knee data use it. fabric-lib recipe in
  `env/fabriclib_mn5.sh`.
- Slurm rejects `acc` partition jobs where CPUs per node ≠ 20 × GPUs per
  node.
- A job step without an exclusive allocation is confined to 20 CPUs. Proxy
  runs with 16 or more worker threads under such a step are lower bounds.

## P-GB200

- `cmp-gpu-001a` → `cmp-gpu-001b`, GPU 0 and `ibp3s0:1` (400 Gb/s IB) per
  node, both on the first Grace NUMA domain. CPU affinity 0–31, proxy workers
  from CPU 8. TCP bootstrap over `bond1`.
- CUDA 13.0.88, GCC 13.3, OpenMPI 4.1.6, rdma-core 50.0, driver 580.159.03.
  Released aarch64 NCCL 2.31.2 and NVSHMEM 3.7.2 wheels.
- The driver uses CDMM: HBM is not an OS NUMA node, and the CPU cannot access
  GPU-resident managed memory directly. GDRCopy 2.5.2
  (`/usr/local/gdrcopy-2.5.2`) provides the CPU mapping of GPU memory.
- NVSHMEM 3.7.2: `NVSHMEM_IBGDA_NUM_DCI=0` means automatic sizing (153 DCIs
  observed), not the default of one. Set it explicitly.
- NVSHMEM/NCCL local and MNNVL paths and NVSHMEM Data Direct are disabled so
  the selected NIC and queue counts stay explicit.
- Build and run instructions: [`Experiments/gb200/README.md`](../Experiments/gb200/README.md).

## Checks for any new measurement

1. **NIC counters.** Port bytes divided by messages should give the payload
   plus the header overhead (~48 B on IB). On RoCE also watch
   `out_of_sequence`, `packet_seq_err` and CNP counters. mlx5 `hw_counters`
   never count traffic on DEVX-created (IBGDA) QPs; use port counters.
2. **Physical bounds.** An implied bandwidth above the link rate is a bug.
3. **Payload validation.** Write a known pattern and check it at the target.
4. **Backend logs.** Confirm the intended transport engaged (IBGDA vs IBRC vs
   fallback). `NVSHMEM_IB_ENABLE_IBGDA=1` overrides
   `NVSHMEM_REMOTE_TRANSPORT=ibrc` for device APIs, so an IBRC baseline must
   also set `NVSHMEM_IB_ENABLE_IBGDA=0`.
