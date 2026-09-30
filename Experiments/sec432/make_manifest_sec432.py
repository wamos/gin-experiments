#!/usr/bin/env python3
"""make_manifest_sec432.py --stamp <results/sec432_validation/STAMP> [--copy-bins] [--jobid ID]

Provenance for a sec432 validation stamp:
  src/tracked.diff        git diff HEAD of the tracked host sources touched by -DSEAM_V2
  src/sec432/             copies of every file in Experiments/sec432 (header, scripts)
  src/SRC_MD5SUMS         md5 of the sources the binaries were built from
  bin/                    (--copy-bins) the exact binaries, build logs, commands.txt, MD5SUMS
  manifest.json           the above plus toolchain/library versions, allocation, node pair,
                          stage logs and an inventory of raw files (rows, first/last UTC)
"""
import argparse, glob, hashlib, json, os, re, shutil, subprocess, time

ap = argparse.ArgumentParser()
ap.add_argument("--stamp", required=True)
ap.add_argument("--copy-bins", action="store_true")
ap.add_argument("--jobid", default=os.environ.get("JOBID"), help="Slurm allocation of the campaign")
a = ap.parse_args()
HERE = os.path.dirname(os.path.abspath(__file__))
E = os.path.dirname(HERE)
ROOT = os.path.dirname(E)
S = os.path.abspath(a.stamp)

def sh(cmd, cwd=None):
    p = subprocess.run(cmd, shell=True, capture_output=True, text=True, cwd=cwd)
    return (p.stdout + p.stderr).strip()

def md5(p):
    h = hashlib.md5()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()

os.makedirs(os.path.join(S, "src", "sec432"), exist_ok=True)
tracked = ["Experiments/mgda_host.cpp", "Experiments/mini_proxy/mproxy_host.cpp", "Experiments/regcost_bench.cu"]
open(os.path.join(S, "src", "tracked.diff"), "w").write(sh("git diff HEAD -- " + " ".join(tracked), cwd=ROOT) + "\n")
new_files = sorted(f for f in glob.glob(os.path.join(HERE, "*")) if os.path.isfile(f))
for f in new_files:
    shutil.copy2(f, os.path.join(S, "src", "sec432", os.path.basename(f)))
src_list = [os.path.join(ROOT, t) for t in tracked] + [os.path.join(E, "mgda_device.cuh"),
            os.path.join(E, "mini_proxy", "mproxy_device.cuh"), os.path.join(E, "mlx5_defs.h")] + new_files
with open(os.path.join(S, "src", "SRC_MD5SUMS"), "w") as f:
    for p in src_list:
        if os.path.exists(p):
            f.write(f"{md5(p)}  {os.path.relpath(p, ROOT)}\n")

bins = {}
bdir = os.path.join(HERE, "bin")
for b in sorted(glob.glob(os.path.join(bdir, "seam2_*"))):
    bins[os.path.basename(b)] = {"md5": md5(b), "bytes": os.path.getsize(b),
                                 "mtime_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(os.path.getmtime(b)))}
if a.copy_bins:
    os.makedirs(os.path.join(S, "bin", "logs"), exist_ok=True)
    for b in glob.glob(os.path.join(bdir, "seam2_*")):
        shutil.copy2(b, os.path.join(S, "bin", os.path.basename(b)))
    for extra in ["commands.txt", "MD5SUMS"] + [os.path.basename(x) for x in glob.glob(os.path.join(bdir, "build_*.log"))]:
        src = os.path.join(bdir, extra)
        if os.path.exists(src):
            shutil.copy2(src, os.path.join(S, "bin", "logs" if extra.startswith("build_") else "", extra))
commands = {}
cfile = os.path.join(bdir, "commands.txt")
if os.path.exists(cfile):
    for line in open(cfile):
        k, _, v = line.partition(": ")
        commands[k.strip()] = v.strip()

NV = os.environ.get("NV372", os.path.expanduser("~/Code/nvshmem-3.7.2"))
NCCL = os.environ.get("NCCL", os.path.expanduser("~/Code/nccl-2.31.2"))
CUDA_HOME = os.environ.get("CUDA_HOME", "/usr/local/cuda")
versions = {
    "nvcc": sh(f"{CUDA_HOME}/bin/nvcc --version | tail -2 | head -1"),
    "nvshmem_tree": sh(f"git -C {NV} describe --tags --always 2>/dev/null || cat {NV}/build/src/include/non_abi/nvshmem_version.h 2>/dev/null | grep -m3 VERSION"),
    "nvshmem_builds": {"372r": f"{NV}/build", "372i": f"{NV}/build-inline (NVSHMEM_ENABLE_ALL_DEVICE_INLINING=ON)"},
    "nccl": sh(f"grep -m3 -E 'define NCCL_(MAJOR|MINOR|PATCH)' {NCCL}/build/include/nccl.h"),
    "openmpi": os.environ.get("MPI", "/usr/local/openmpi"),
    "gdrcopy": sh("ls /usr/lib64/libgdrapi.so.* 2>/dev/null | head -2"),
    "experiments_git": sh("git rev-parse HEAD", cwd=ROOT),
    "experiments_dirty_files": int(sh("git status --short | wc -l", cwd=ROOT) or 0),
}
raw = []
for fn in sorted(glob.glob(os.path.join(S, "raw", "*.csv"))):
    rows = [l for l in open(fn) if l.startswith(("seam2,", "pc,")) and not l.startswith(("seam2,impl", "pc,impl"))]
    utcs = re.findall(r"(\d{4}-\d\d-\d\dT\d\d:\d\d:\d\dZ)", "".join(rows))
    raw.append({"file": os.path.relpath(fn, S), "rows": len(rows), "first_utc": min(utcs) if utcs else None,
                "last_utc": max(utcs) if utcs else None, "md5": md5(fn)})
hostfile = os.path.join(S, "hostfile")
manifest = {
    "stamp": os.path.basename(S),
    "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    "allocation": {"jobid": a.jobid, "nodes": open(hostfile).read().split() if os.path.exists(hostfile) else None,
                   "roles": "rank 0 = first node (submitting GPU, initiator); rank 1 = target",
                   "gpu": "GPU 0 (0000:42:00.0) on both nodes, NIC mlx5_0 (PXB), 200 Gb/s NDR IB, MTU 4096"},
    "comparison_stamp": "results/regcost_review/20260913T173550Z/r2_seam",
    "binaries": bins, "build_commands": commands, "versions": versions,
    "sources": open(os.path.join(S, "src", "SRC_MD5SUMS")).read().splitlines(),
    "stage_logs": sorted(os.path.relpath(x, S) for x in glob.glob(os.path.join(S, "logs", "*"))),
    "raw": raw,
}
json.dump(manifest, open(os.path.join(S, "manifest.json"), "w"), indent=1)
print(f"manifest: {len(bins)} binaries, {len(raw)} raw files, {len(new_files)} sec432 files -> {S}/manifest.json")
