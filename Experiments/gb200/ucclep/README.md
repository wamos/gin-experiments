# UCCL-EP T1 on GB200

Builds `Experiments/ucclep_bench.cu` against UCCL commit
`a3d520e050f34dabfa5830d3d9824b58c9d8a4e0` with one proxy worker, eight
channels, DMA-BUF and native `sm_100`. The recipe only compiles.

```sh
python3 Experiments/gb200/ucclep/build.py [--out NEW_DIR] [--uccl-source CHECKOUT] \
  [--cuda /usr/local/cuda-13.0] [--mpi-root ...] [--cpus 72-87] [--jobs 3]
```

Output goes to a new `build/gb200/ucclep-T1-<UTC>.<id>/`; an existing path is
rejected. The build verifies the harness and patch hashes, fetches the pinned
source, applies both patches, and records commands, logs, hashes and SASS.

Patches:

- `uccl.patch`: allows the worker-count override and removes an unused
  `<arm_acle.h>` include that clashes with CUDA's `__clz` under GCC 13.
- `harness.patch`: replaces the harness's wildcard `/dev/shm/uccl_barrier_*`
  cleanup with per-process barrier names (`UCCL_BENCH_ISOLATED_BARRIERS`).
  Valid only for one rank per node. Device code is unchanged (SASS compared in
  `reference-build/device-sass-comparison.json`).

## Running

```sh
env CUDA_VISIBLE_DEVICES=0 UCCL_IB_HCA=ibp3s0 UCCL_SOCKET_IFNAME=bond1 \
  UCCL_ATOMICS_USE_HOST_MEMORY=1 taskset -c 0-31 ucclep_bench_T1 \
  --dev ibp3s0 --mode putc --bytes 8 --warmup 20 --iters 200 --header
```

- `UCCL_ATOMICS_USE_HOST_MEMORY=1` puts the signaling buffer in pinned host
  memory; the payload stays in GPU memory. Record it with the results.
- Set `UCCL_IB_HCA` and `--dev` consistently: an inherited `UCCL_IB_HCA` wins.
- Workers may pin outside the taskset; check `[bench] AFFINITY` on both ranks.
- The CSV row is printed before validation; check exit status and mismatches.

Metric limits:

- `issue` times the enqueue only; `putc` adds the same-FIFO QUIET.
- `msgrate` includes the final all-channel QUIET in its interval.
- `latload` background columns and BGREADY count **enqueued** operations, not
  completions. Do not compare them with completed-rate columns of other stacks.
  T1 needs `--probe-ring same` or `thread` (the default `other` rejects T1).
- The RTT probe always sends 8 B.

`reference-build/` keeps the original build's commands, provenance and hash
manifests (binary SHA256
`0b5a99da28090fab7cf7eedd33183d952758b42a77e55821cbc7bb308ec95542`).
