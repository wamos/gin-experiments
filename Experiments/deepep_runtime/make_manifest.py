#!/usr/bin/env python3
"""make_manifest.py --stamp results/deepep_runtime/<stamp> [--deepep DIR] [--rt DIR]

manifest.json: exact commands, source/binary identities, configuration, timing contracts, launches with exit codes and
validity (excluded runs listed explicitly), and limitations. Reads only archived files in the stamp plus the two DeepEP
checkouts (read-only).
"""
import argparse
import glob
import hashlib
import json
import os
import re
import subprocess

ap = argparse.ArgumentParser()
ap.add_argument("--stamp", required=True)
ap.add_argument("--deepep", default=os.environ.get("DEEPEP", os.path.expanduser("~/Code/DeepEP")),
                help="production DeepEP checkout (build_rt.sh $DEEPEP)")
ap.add_argument("--rt", default=os.environ.get("RT", os.path.expanduser("~/Code/DeepEP-rt")),
                help="instrumented DeepEP clone (build_rt.sh $RT)")
args = ap.parse_args()
S = os.path.abspath(args.stamp)
PROD = args.deepep
RT = args.rt
HERE = os.path.dirname(os.path.abspath(__file__))


def md5(p):
    try:
        return hashlib.md5(open(p, "rb").read()).hexdigest()
    except OSError:
        return None


def git(repo, *a):
    try:
        return subprocess.run(["git", "-C", repo, *a], capture_output=True, text=True).stdout.strip()
    except OSError:
        return None


def read(p):
    try:
        return open(p).read()
    except OSError:
        return None


so = "deep_ep/_C.cpython-312-x86_64-linux-gnu.so"
ninja = read(os.path.join(S, "raw/build/full/build.ninja")) or ""
flags = {k: v.strip() for k, v in re.findall(r"^(cuda_post_cflags|cuda_dlink_post_cflags|cflags) = (.*)$", ninja, re.M)}

runs, excluded, sample_meta = [], [], None
for rdir in sorted(glob.glob(os.path.join(S, "raw/runs/*/*/r*"))):
    cmd = read(os.path.join(rdir, "cmd.txt")) or ""
    rc = re.search(r"^rc (\d+) elapsed_s (\d+)", cmd, re.M)
    ranks = []
    for j in sorted(glob.glob(os.path.join(rdir, "rank*.json"))):
        m = json.load(open(j))
        sample_meta = sample_meta or m
        ranks.append(dict(rank=m.get("rank"), host=m.get("host"), cuda_device=m.get("cuda_device"), pci_bus_id=m.get("pci_bus_id"),
                          valid=m.get("valid"), C_md5=m.get("C_md5"), errors=len(m.get("errors", []))))
    entry = dict(dir=os.path.relpath(rdir, S), command=cmd.strip().splitlines(), rc=int(rc.group(1)) if rc else None,
                 elapsed_s=int(rc.group(2)) if rc else None, ranks=ranks,
                 valid=bool(ranks) and len(ranks) == 8 and all(r["valid"] for r in ranks) and (rc is not None and rc.group(1) == "0"))
    runs.append(entry)
    if not entry["valid"]:
        excluded.append(dict(dir=entry["dir"], rc=entry["rc"], valid_ranks=sum(bool(r["valid"]) for r in ranks),
                             reason="rc!=0, missing ranks or a rank failed validation (see its rank*.json errors/iteration_check_failures)"))

manifest = dict(
    experiment="deepep_runtime",
    stamp=os.path.basename(S),
    placement=dict(nodes=["kolyoz58", "kolyoz59"], rank0_node="kolyoz58", ranks_per_node=4,
                   gpu_nic="GPU i <-> mlx5_{0,1,4,5}[i] (PXB); NVSHMEM selects the nearest HCA",
                   slurm_jobs=["1559536 (builds, smoke)", "1561452 (smoke4, matrix)"]),
    sources=dict(
        deepep_commit=git(PROD, "rev-parse", "HEAD"), deepep_describe=git(PROD, "describe", "--tags", "--always"),
        deepep_installed_version="2.1.0+local (editable finder -> production_checkout)",
        production_checkout=PROD, production_dirty=git(PROD, "status", "--short"),
        instrumented_checkout=RT, instrumented_commit=git(RT, "rev-parse", "HEAD"),
        instrumentation_patch=os.path.relpath(os.path.join(S, "raw/build/patch/instrumentation.patch"), S),
        instrumentation_patch_md5=md5(os.path.join(S, "raw/build/patch/instrumentation.patch")),
        instrument_script_md5=md5(os.path.join(HERE, "instrument_ll.py")),
        harness_md5={f: md5(os.path.join(HERE, f)) for f in sorted(os.listdir(HERE)) if f.endswith((".py", ".sh"))}),
    binaries=dict(
        production_C_so=os.path.join(PROD, so), production_C_so_md5=md5(os.path.join(PROD, so)),
        instrumented_C_so=os.path.join(RT, so), instrumented_C_so_md5=md5(os.path.join(RT, so)),
        test_low_latency_py_md5=md5(os.path.join(PROD, "tests/legacy/test_low_latency.py")),
        instrumented_build_md5s=read(os.path.join(S, "raw/build/full/binary.md5")),
        linked_needed_rpath_identical=read(os.path.join(S, "raw/build/linked/readelf_production.txt")) ==
        read(os.path.join(S, "raw/build/linked/readelf_instrumented.txt"))),
    libraries=dict(torch=(sample_meta or {}).get("torch"), nvshmem="nvidia-nvshmem-cu13 3.4.5 (venv wheel)",
                   nccl="nvidia-nccl-cu13 2.30.7 (venv wheel)", cuda="13.0 (V13.0.88)", gcc="12.3.0",
                   driver="580.95.05 (open kernel module)", build_env=read(os.path.join(S, "raw/build/full/build_env.txt"))),
    build=dict(commands=["Experiments/deepep_runtime/build_rt.sh patch|tu|full (OUT=<stamp>/raw/build/...)",
                         "production build: unchanged (<production_checkout>/build/temp.linux-x86_64-cpython-312/build.ninja)"],
               instrumented_nvcc_flags=flags, arch="sm_90 (TORCH_CUDA_ARCH_LIST default 9.0)",
               notes="setup.py build_ext --inplace; LIBRARY_PATH=<venv>/nvidia/nccl/lib required for -l:libnccl.so.2"),
    configuration=dict(
        shape=dict(nodes=2, gpus_per_node=4, tokens_per_rank=128, hidden=7168, topk=8, experts=288, local_experts=36),
        dispatch=dict(use_fp8=True, round_scale=False, use_ue8m0=False, async_finish=False, return_recv_hook=False,
                      kernel="internode_ll::dispatch<true,false,7168>", launch="96 SMs x 960 threads (3 warp groups x 10 warps)"),
        combine=dict(dtype="bf16", use_logfmt=False, zero_copy=False, async_finish=False, return_recv_hook=False,
                     kernel="internode_ll::combine<false,7168,11,4>", launch="128 SMs x 960 threads, dynamic smem 1024 B"),
        transport=dict(nvl="allow_nvlink_for_low_latency_mode=True (NVSHMEM_DISABLE_P2P=0): same-node peers P2P, same rank local",
                       rdma="--disable-nvlink (NVSHMEM_DISABLE_P2P=1): all peers IBGDA, same rank still a local copy"),
        nvshmem=dict(NVSHMEM_IBGDA_NUM_RC_PER_PE=36, NVSHMEM_QP_DEPTH=1024, use_async_postsend=0,
                     cumem_granularity="2^29", completion_contract="no explicit CQ polls in LL dispatch/combine; completion is "
                     "application-level (count/flag atomics + busy waits); doorbell every 4th data message per QP, atomics always"),
        routes=dict(dir="raw/routes", policy="test_low_latency.py generation order, seed 1+rank, 10 random masked entries/rank",
                    md5sums=read(os.path.join(S, "raw/routes/MD5SUMS")))),
    timing_contracts=dict(
        event="CUDA events on the caller stream: ev0 before the dispatch host call, ev1 after it, ev2 after the combine host call; "
              "includes DeepEP stream_wait handoffs, the comm-stream kernel, allocations, any GPU-idle host gap",
        prelude="outside the interval: tag writes, trace selection, flush_l2_cache, torch.cuda._sleep(2e7)+all_reduce (bench_kineto alignment)",
        validation="outside the interval, GPU-side keyed checks per timed iteration; untimed perf validations at start/block ends/end",
        kernel="kineto CUDA activity durations of the two named kernels, separate profiled launches (30 per mode)",
        marks="lane-0 %globaltimer stamps at existing sync points (instrumented modes C/CD/F); resolution 32 ns",
        records="per-call lane-0 stamps in nvshmemi_ibgda_put_nbi_warp / amo_nonfetch_add (modes D/DE/CD/F)",
        iterations="warmup 50; timed 60 per mode in blocks of 10 rotated across modes; census 20 free-running"),
    variants=dict(A="production extension", B="instrumented, rt_mode 0", C="marks", D8="records on 1/8 SM-warps", D32="1/32",
                  DE8="D8 + empty stamp control", CD8="marks + D8 records (same execution)", F="all marks + all records (diagnostic/census)"),
    sampling_rule="SM-warp (sm, w) recorded in record launch k iff (7*sm + 3*w + 5*k + repeat) % P == 0",
    runs=runs,
    excluded_runs=excluded,
    limitations=[
        "Instrumented dispatch codegen differs from production (production spills 28/32 B in a loop; instrumented none).",
        "Timed combine keeps the original perf-test contract: fixed input rows (same work) that do not match the nondeterministic slot order; combine body correctness is checked in untimed perf validations.",
        "mlx5 hw_counters rx_write/atomic_requests do not refresh within a bracket; per-NIC reconciliation uses port counters (lower bound only).",
        "Census launches run without the all_reduce prelude (no NCCL traffic inside the bracket); their waits include launch skew.",
        "kolyoz41<->kolyoz58 asymmetry repeat not run (nodes fixed to kolyoz58-59).",
        "No figures produced: tables only."])
out = os.path.join(S, "manifest.json")
json.dump(manifest, open(out, "w"), indent=1, default=str)
print(f"wrote {out}: {len(runs)} runs, {len(excluded)} excluded")
