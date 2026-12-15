# DevComm launch overhead

Measures the host cost that the TorchPass interceptor's DevComm hooks add to kernel launches and
copies. It is the benchmark of the DevComm Stage 3e plan: every Stage 3 sub-stage (3a, 3b, 3c, 3d)
is measured with it at its head, and the difference from the previous head is what that stage added.
The target is under 0.5 µs added per armed plain launch.

The binary needs no CUDA toolkit. It loads `libcuda` from the host driver and NCCL 2.30.7 from the
image, JITs three empty PTX kernels, and resolves driver entry points through `cuGetProcAddress`,
the path cudart takes, so the interceptor's wrappers apply. It is run once with no interceptor, then
with `LD_PRELOAD` of each staged head's `libnetwork_interceptor.so`.

## What it measures

Launches are timed in batches of 128 (below the launch queue depth, so no launch blocks), timed
before the stream sync. Copies are timed one by one. Each case reports p50, mean and p99 in ns.

| Phase | Case | What it exercises | Stage that changes it |
|---|---|---|---|
| unarmed | `plain` | launch with no live window or DevComm | 3b (one atomic check) |
| unarmed | `htod_4k/64k/256k` | host-to-device copy, nothing live | 3a Part A |
| armed | `plain` (1, 4, 8 threads) | launch whose parameters touch no peer | 3b Part A |
| armed | `lsa` (1, 4, 8 threads) | launch taking an LSA address | 3b Part A (counted) |
| armed | `devcomm` (1, 4, 8 threads) | launch taking the DevComm by value | 3b Part A (counted) |
| armed | `htod_4k/64k/256k` | host-to-device copy with a DevComm live | 3a Part A scan |
| armed | `table_copy` | copy of a table of peer LSA addresses | 3a Part C (recorded) |
| armed | `via_table` | launch given that table's address | 3a Part C + 3b (counted) |
| armed | `dtod_window_4k` | device-to-device copy into the window | 3b Part B (counted) |
| armed | `dtod_plain_4k` | device-to-device copy elsewhere | 3b Part B (checked) |
| armed | `devcomm_copy` | the DevComm copied to device memory | 3a Part A (decline), Part D (recorded) |
| armed | `via_devcomm_copy` | launch given that copy's address | 3a Part D + 3b (counted) |

"Armed" means two ranks (one process per GPU) have a communicator, one symmetric window and one
DevComm, so the hooks are live. Only rank 0 is timed. The DevComm-copy cases run last: on a head
with Part A but no Part D, that copy marks the job declined.

New stages add rows here (3c's `ncclEp*` cut, 3d's per-pair counters and wider copy coverage).

## Running

```bash
# 1. Build the interceptor at each head and stage it (git-ignored interceptors/<head>/).
devcomm-launch-overhead/stage_interceptors.sh base=<tree> 3a=<tree> 3b=<tree>
# 2. Build the image, import it on one node, run, collect, summarize.
CUTOFF_HEADS=3b devcomm-launch-overhead/run/run_node.sh bb2 baseline 3
```

`run_node.sh` needs two GPUs on the node (`GPUS`, default `0,1`) and writes the logs, `all.txt` and
`summary.md` under `~/codex_repo/logs/devcomm-launch-overhead/<run>`. `CUTOFF_HEADS` also runs those
heads with `TORCHPASS_DEVCOMM_LAUNCH_CUT=0`, as a control.
