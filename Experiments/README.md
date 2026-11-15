# Benchmarks

Every benchmark runs two ranks, one GPU + one NIC each, unless noted.
Platform setup and traps are in [`../docs/PLATFORMS.md`](../docs/PLATFORMS.md).
Binaries are not committed; build them as below.

| Source | Binary | What it drives |
|---|---|---|
| [`../mini-gda/`](../mini-gda/README.md) (Bazel) | `mgda_bench_*` | mini-gda: hand-written IBGDA over mlx5 DEVX |
| `mini_proxy/` | `mproxy_bench` | mini-proxy: GPU descriptors → host rings → verbs |
| `ibgda_bench.cu` | `ibgda_bench_*` | NVSHMEM IBGDA / IBRC (public and internal API) |
| `gin_bench.cu`, `gin_bench_sync.cu` | `gin_bench_*` | NCCL GIN device API (GDAKI and GIN Proxy backends) |
| `ucclep_bench.cu` | `ucclep_bench_T*` | UCCL-EP proxy through its device API |
| `mscclpp_bench.cu`, `mscclpp-constref.patch` | `mscclpp_bench*` | MSCCL++ ProxyService / PortChannel |
| `fabriclib_native/` (Rust), `fabriclib_bench.py` | `fabriclib_native_bin` | fabric-lib (pplx-garden), host-initiated WRITE+IMM |
| `regcost_bench.cu`, `regprim_bench.cu`, `../lib/regseam.cuh` | `regcost_*`, `regprim_*` | registers and occupancy the communication path costs a kernel |
| `hazard_bench.cu` | `hazard_bench_*` | consumer flag discipline vs stale payload reads |
| `occ_bench.cu` | `occ_bench_*` | old register/occupancy test (superseded by regcost) |
| `hostknee_bench.c`, `hostknee_a2a.c` | | host-verbs NIC context knee (no GPU) |
| `ladder_smid_probe.cu` | | records the SM each block of a launch geometry lands on |
| `gpu_burn_pib.cu` | | warms one GPU without network traffic |
| `uar_map_test.c` | | checks whether a NIC UAR page can be mapped into the GPU |

Subdirectories: `gb200/` (P-GB200 build, runner and audit, see its README),
`deepep_runtime/` (DeepEP instrumentation and analysis), `sec432/` (kernel-cost
validation campaign). Shared kernel-cost headers are in `../lib/`.

## mini-proxy

GPU threads push 16 B descriptors into R host-pinned rings; T host threads
(thread t owns rings t, t+T, …) post them as RDMA WRITEs on one RC QP per
thread, chained up to B per `ibv_post_send`, and publish per-ring completion
counters the GPU polls. `--compl gpu` publishes completion into GPU memory
through GDRCopy. Flags: `--threads T --rings R --chain B
--mode issue|putc|rtt|msgrate|latload --ctas --cta-threads --bg-ctas
--probe-ring same|other --cpu-base`. `--local --worker fifo-only` measures the
host handoff alone, without MPI or a NIC.

## NVSHMEM: `ibgda_bench.cu`

| Mode | Measures |
|---|---|
| `msgrate` / `msgrate_p` / `msgrate_multi` | many puts in flight, one quiet at the end |
| `put_lat` / `p_lat` | one thread, put + quiet per iteration |
| `sig_lat` | `putmem_signal_nbi` + quiet |
| `wqecost` | put without completion wait (GPU issue cost); `--inflight K` bounds outstanding WQEs |
| `rtt` | ping-pong via put_signal + `signal_wait_until` (valid only at npes = 2) |
| `latload` | `rtt` probe against `--bg-ctas` background CTAs on a second stream |
| `internal_*` | same via NVSHMEM's internal transport calls (`-DBENCH_INTERNAL`) |
| `activeqp` | active-QP (context) scaling for the knee experiments |

Build (needs `-rdc=true` and a built NVSHMEM tree `$N`):

```bash
build() {  # build <src> <out> [extra nvcc flags...]
  local src=$1 out=$2; shift 2
  nvcc -O3 -std=c++17 -rdc=true -arch=sm_90 -ccbin g++ "$@" \
    -I$N/build/src/include -I$N/src/include -I$MPI/include "$src" -o "$out" \
    -L$N/build/src/lib -lnvshmem_host -lnvshmem_device -L$MPI/lib -lmpi -lcuda -lcudart
}
build ibgda_bench.cu ibgda_bench_372
build ibgda_bench.cu ibgda_bench_int372 -DBENCH_INTERNAL
```

The `internal_*` kernel bodies carry an `#ifdef __CUDA_ARCH__` guard because
`ibgda_device.cuh` hides its contents from nvcc's host pass. NVSHMEM 3.7.2
removed `nvshmemi_ibgda_quiet`; the internal modes call
`nvshmemi_transfer_quiet<SCOPE>(false)`, which adds one dispatch branch.

## NCCL GIN: `gin_bench.cu`

Drives an 8 B (or payload-swept) put through NCCL's device API (`ncclGin`)
over the GDAKI or GIN Proxy backend. Built against NCCL 2.31.2
(`env/nccl231_gin_env.sh`); nvcc needs `-I$CUDA_HOME/include/cccl` under
CUDA 13 and the rpath through `-Xlinker`. `gin_bench_sync.cu` adds one
`__syncwarp()` that keeps producer lanes together (the synchronization control
from the P-GB200 GDAKI investigation).

```bash
nvcc -O3 -std=c++17 -arch=sm_90 -ccbin g++ --expt-relaxed-constexpr \
  -I$NCCL/build/include -I$CUDA_HOME/include/cccl -I$MPI/include \
  gin_bench.cu -o gin_bench_231s \
  -L$NCCL/build/lib -lnccl -L$MPI/lib -lmpi -lcuda -lcudart \
  -Xlinker -rpath -Xlinker $NCCL/build/lib -Xlinker -rpath -Xlinker $MPI/lib
```

## Other builds

| Binary | Build |
|---|---|
| `gin_bench_231s`, `ibgda_bench_372s`, `ibgda_bench_int372s` | `../scripts/proxies/build_sec43.sh` (logs every command and md5) |
| `ucclep_bench_T*` | `../scripts/proxies/build_ucclep_kolyoz.sh` (UCCL checkout in `UCCL_SRC`) |
| `mscclpp_bench`, `mscclpp_bench_tuned` | `../scripts/proxies/build_mscclpp_kolyoz.sh` (MSCCL++ v0.10.0, stock and with `mscclpp-constref.patch`) |
| `fabriclib_native` | `fabriclib_native/build.sh` (pplx-garden checkout next to this repository, or `PPLX_GARDEN`) |
| `regcost_*`, `regprim_*`, seam binaries | `build_regcost.sh`, `build_regseam.sh`; P-IB kernel-cost campaign: `sec432/build_sec432.sh` |
| P-GB200 binaries | `gb200/README.md` |
| `hazard_bench`, `occ_bench` | NVSHMEM programs: the `build` function in the NVSHMEM section |
| `ladder_smid_probe`, `gpu_burn_pib` | `nvcc -O3 -arch=sm_90 <file>.cu -o <name>` |
| `hostknee_bench`, `hostknee_a2a`, `uar_map_test` | the build line in each file's header comment |


## Loaded-probe protocol (`latload`)

Shared by mini-proxy, `gin_bench`, `ibgda_bench`, `ucclep_bench` and
`mscclpp_bench`:

- **Background-ready handshake.** With `--bg-ctas > 0` the probe starts only
  after every background CTA has completed one batch, plus `--bg-settle-ms`
  (default 50) and an MPI barrier. Timeout after 30 s (`BGREADY timeout`).
- **Carried rate.** `bg_win_mmps` is the background rate completed during the
  probe window; `bg_peer_win_mmps` is the peer's. `bg_mmps` is the whole-run
  offered rate. For mini-proxy `bg_win_mmps` counts CQEs (carried, not offered).
- **Geometry.** Five columns are appended to every row:
  `bg_win_mmps,bg_peer_win_mmps,producers_per_queue,queues,queue_slots`.
  A cell with more producers per queue than slots exits before running unless
  `--allow-oversub` is given.
- `--bg-pace-ns N` sleeps N ns between background puts (matched-rate control).
- `--dump <path>` writes one `iter,ns` line per probe sample.
- Nonzero exit on BGREADY timeout, oversubscription or payload mismatch.

## Kernel cost: `regcost_bench.cu`, `regprim_bench.cu`, `regseam.cuh`

`regcost_bench.cu` sweeps register pressure × {compute, stream, persist} ×
{none, dormant, live, live+completion} per implementation leg (NVSHMEM 3.7.2
`-rdc` / inlined / P2P-only, mini-gda, DeepEP vendored path, NCCL GIN).
`regprim_bench.cu` holds one minimal kernel per primitive, never launched;
its numbers come from the linked binary (`capture_static.sh`:
`cuobjdump -res-usage` plus a SASS gate that the dormant path is really
present). `regseam.cuh` is the seam kernel shared by mini-gda, mini-proxy,
NVSHMEM and GIN (`--mode seam`). Builds: `build_regcost.sh`, `build_regseam.sh`; driver:
`../scripts/kernelcost/run_regcost.sh`.

Traps: NVSHMEM's device code is built at `--maxrregcount=32`; a dormant put at
512 threads per block can make a kernel unlaunchable (a `blocks=0` row is a
result, not an error); DeepEP's vendored header needs `compiled.cuh`
pre-included and lives in `namespace deep_ep::legacy`.

## `hazard_bench.cu`

The producer publishes a payload and then a flag; the consumer spins on the
flag (`--mode acquire|relaxed|signal_wait`) and counts payload words older than
the flag. `--bg-ctas ≥ 1` livelocks; only unloaded rows are valid.
