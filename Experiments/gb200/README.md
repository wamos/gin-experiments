# P-GB200 build and runner

Arm / Blackwell build and a two-node runner for the one-operation (`sec62`)
and proxy design-space (`sec43`) experiments on GB200. Platform facts:
[`docs/PLATFORMS.md`](../../docs/PLATFORMS.md#p-gb200). Results are under
`results/gb200/`.

## Build and stage

Needs CUDA 13.0, OpenMPI, rdma-core headers, the released NCCL 2.31.2 and
NVSHMEM 3.7.2 (aarch64 CUDA 13 wheels; library hashes in
`results/gb200/20260913-build-final/inputs.sha256`) and NVSHMEM's matching
source headers. The build scripts read `NCCL_ROOT`, `NVSHMEM_ROOT`,
`NVSHMEM_SOURCE`, `CUDA_ROOT` and `MPI_ROOT`; `stage.py` takes `--nccl`,
`--nvshmem` and `--peer`.

```bash
# From the repo root. Use fresh output directories.
GB200_OUT="$PWD/build/gb200/minimal" bash Experiments/gb200/build-minimal.sh
OUT="$PWD/build/gb200/libraries" bash Experiments/gb200/build-libraries.sh
python3 Experiments/gb200/stage.py \
  --minimal-build build/gb200/minimal --library-build build/gb200/libraries
```

`stage.py` copies only the built artifacts into `/tmp/dissecting-gin-gb200` on
both nodes and checks the peer's SHA256 hashes. Run it between campaigns.
`build-proxy-gdrcopy.sh` builds mini-proxy with GDRCopy (`--compl gpu`);
stage it with `stage.py --gdrcopy /usr/local/gdrcopy-2.5.2`. The mini-gda floor
is `o5p2d` (see `Experiments/README.md`).

## Run

```bash
python3 Experiments/gb200/run.py --suite <suite> --repeats 3 --out results/gb200/<name>
```

Suites: `smoke`, `oneop`, `fifo`, `load` (use `--timeout 900`), `capacity`,
`controls`, `scope`, `ordering`, `placement`, `payload`, `proxy-gpuack`,
`ucclep`. Options: `--dry-run` prints the matrix, `--only REGEX` selects cells,
`--keep-going` continues past failed cells, `--resume` continues the same
matrix with the same staged hashes, `--nccl-ras-enable {0,1}` sets NCCL RAS
explicitly, `--peer`, `--nic`, `--interface` and `--gpu` select the endpoints.
Touch the campaign's `STOP` file to stop between cells.

Each repetition is a new process launch, with a deterministic random cell order.
The runner checks GPU occupancy before every cell, serializes campaigns with a
file lock, bounds each rank and the coordinator with timeouts, and snapshots
GPU UUIDs, clocks, processes and IB counters at both ends. The rank wrapper
clears inherited transport variables, prints the binary hash and restricts
CPU affinity. NVSHMEM P2P/MNNVL/Data Direct and NCCL local/MNNVL paths are off.
**Set the NVSHMEM DCI count explicitly** (one is the default; zero means
automatic sizing).

Timer control (lower bound of back-to-back `%globaltimer` reads, never a
latency correction; see [`timer-control.md`](timer-control.md)):

```bash
python3 Experiments/gb200/run_timer.py --repeats 3 --out results/gb200/<name>
```

`mproxy_bench --local --worker fifo-only` measures the host handoff with no MPI
or NIC. `--ring-loc` places descriptors and `--ack-loc` the counters
(`pinned`, `system-host`, `managed-host`; `managed-gpu` fails on this machine
because the CPU cannot access GPU-resident managed memory).

UCCL-EP: build per [`ucclep/README.md`](ucclep/README.md), stage with
`stage.py --ucclep`, run `--suite ucclep`. Its issue, completion, RTT and
finite-rate rows are valid; its enqueue-based loaded counters are not
completed work.

## Validate and summarize

A cell is accepted when it exits zero, has the expected sample count, passes
the payload/protocol checks for its mode, shows the expected backend in its log,
and moves at least one packet per RDMA write on both endpoints. Counter
snapshots include warm-up and drains, so they are a necessary check, not a
trace of the timed kernel.

```bash
python3 Experiments/gb200/audit.py results/gb200/<campaign> --write > audit.json
python3 Experiments/gb200/summarize.py results/gb200/<c1> results/gb200/<c2> \
  --out results/gb200/<summary> --plots
python3 Experiments/gb200/paper_assets.py --summary results/gb200/<summary> \
  --out results/gb200/<assets>
```

Audits write hash-bound sidecars; they can exclude a run but never rescue an
invalid one. `paper_assets.py` accepts only complete three-run groups.
`compare_capacity.py` compares GB200 mini-proxy capacity with the matching P-IB
`sec43` cells. `summarize.py` needs only the standard library (matplotlib for
`--plots`). Unit tests: `python3 -m unittest discover -s tests` from this
directory.
