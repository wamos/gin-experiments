#!/usr/bin/env bash
# Static-resource capture + SASS dormant-path gate for the regcost experiment.
#
#   OUT=../results/regcost/<STAMP> ./capture_static.sh
#
# Produces in $OUT:
#   static_resources.csv   linked-binary resource usage per kernel
#                          (cuobjdump -res-usage: the authoritative numbers;
#                          the per-TU ptxas -v view in build_*.log excludes
#                          the linked call graph under -rdc)
#   spills.csv             per-function spill loads/stores from the ptxas -v
#                          build logs (per-TU view, recorded as such)
#   sass_gate.csv          PASS/FAIL per dormant kernel: the network path must
#                          survive compilation behind the runtime-false branch.
#                          PASS = dormant body contains the call/doorbell
#                          machinery (CALL.ABS.NOINC for -rdc ABI calls, or
#                          MEMBAR + ST.E.STRONG for inlined paths) AND is
#                          larger than its NET=none sibling.
#   deepep_anchors.csv     shipped DeepEP kernel register points read from the
#                          per-TU objects on disk (built against NVSHMEM 3.4.5
#                          wheel + NCCL 2.30.7 with DeepEP's own flags,
#                          --register-usage-level=10; anchor=1, causal=0).
set -u
cd "$(dirname "$0")"
CUDA_HOME=${CUDA_HOME:-/usr/local/cuda}
OUT=${OUT:-.}
DEEPEP=${DEEPEP:-$HOME/Code/DeepEP}
mkdir -p "$OUT"
export PATH=$CUDA_HOME/bin:$PATH

BINARIES=${BINARIES:-"regcost_372r regcost_372i regcost_372p regcost_mgda \
regcost_gin231 \
regprim_372r regprim_372i regprim_372p regprim_mgda regprim_dep345 regprim_gin231"}

python3 - "$OUT" $BINARIES <<'EOF'
import re, subprocess, sys, os

out = sys.argv[1]
bins = sys.argv[2:]

TAG = {"372r": ("nvshmem", "rdc"), "372i": ("nvshmem", "inline"),
       "372p": ("nvshmem", "p2p-only"), "mgda": ("mgda", "inline"),
       "dep345": ("deepep", "rdc"), "gin231": ("gin", "device-api")}

def cuobjdump(args):
    return subprocess.run(["cuobjdump"] + args, capture_output=True,
                          text=True).stdout

def demangle(n):
    return subprocess.run(["c++filt", n], capture_output=True,
                          text=True).stdout.strip()

def parse_res(text):
    """-res-usage output -> {mangled: {REG,STACK,SHARED,LOCAL}}"""
    res, cur = {}, None
    for line in text.splitlines():
        m = re.match(r"\s*Function (\S+):", line)
        if m:
            cur = m.group(1); continue
        if cur and "REG:" in line:
            d = dict(re.findall(r"(\w+(?:\[\d\])?):(\d+)", line))
            res[cur] = d; cur = None
    return res

def kern_axes(dem):
    """k_regcost<NLIVE, WORK, NET>(KArgs) -> (nlive, work, net)"""
    m = re.search(r"k_regcost<(\d+),\s*(\d+),\s*(\d+)>", dem)
    if not m: return None
    w = ["compute", "stream", "persist"][int(m.group(2))]
    n = ["none", "dormant", "live", "livecq"][int(m.group(3))]
    return int(m.group(1)), w, n

rows, prim_rows = [], []
for b in bins:
    if not os.path.exists(b):
        print(f"[capture] MISSING {b}", file=sys.stderr); continue
    tag = b.split("_", 1)[1]
    impl, pack = TAG.get(tag, (tag, "?"))
    res = parse_res(cuobjdump(["-res-usage", b]))
    for mangled, d in res.items():
        dem = demangle(mangled)
        base = [b, impl, pack, tag, d.get("REG", "0"), d.get("STACK", "0"),
                d.get("LOCAL", "0"), d.get("SHARED", "0")]
        ax = kern_axes(dem)
        if ax:
            rows.append([*base[:4], ax[1], ax[2], str(ax[0]), *base[4:]])
        elif b.startswith("regprim") and dem.startswith("k_"):
            prim_rows.append([*base[:4], dem.split("(")[0][2:], *base[4:]])

with open(f"{out}/static_resources.csv", "w") as f:
    f.write("binary,impl,packaging,tag,work,net,nlive,regs,stack,lmem,smem\n")
    for r in rows: f.write(",".join(r) + "\n")
    f.write("# regprim kernels below: work=primitive name, net/nlive blank\n")
    for r in prim_rows:
        f.write(",".join([*r[:4], r[4], "", "", *r[5:]]) + "\n")
print(f"[capture] static_resources.csv: {len(rows)} regcost + "
      f"{len(prim_rows)} regprim rows")

# ---- spills from ptxas -v build logs (per-TU view) ----
sp = []
for b in bins:
    log = f"build_{b}.log"
    if not os.path.exists(log): continue
    cur = None
    for line in open(log, errors="replace"):
        m = re.search(r"Function properties for (\S+)", line)
        if m: cur = m.group(1)
        m = re.search(r"(\d+) bytes spill stores, (\d+) bytes spill loads",
                      line)
        if m and cur:
            sp.append([b, demangle(cur).split("(")[0], m.group(1), m.group(2)])
            cur = None
with open(f"{out}/spills.csv", "w") as f:
    f.write("binary,function,spill_store_bytes,spill_load_bytes\n")
    for r in sp: f.write(",".join(r) + "\n")
print(f"[capture] spills.csv: {len(sp)} rows (per-TU ptxas view)")

# ---- SASS dormant-path gate ----
gate, fails = [], 0
for b in bins:
    if not b.startswith("regcost") or not os.path.exists(b): continue
    sass = cuobjdump(["-sass", b])
    funcs = {}
    for chunk in re.split(r"\n\t\tFunction : ", sass)[1:]:
        name = chunk.split("\n", 1)[0]
        funcs[demangle(name).split("(")[0]] = chunk
    for dem, body in funcs.items():
        m = re.search(r"k_regcost<(\d+), ?(\d+), ?1>", dem)
        if not m: continue
        sib = re.sub(r", ?1>", ", 0>", dem)
        none_body = funcs.get(sib, "")
        n_call = body.count("CALL.ABS.NOINC")
        n_membar = body.count("MEMBAR")
        # CUDA 13 SASS: doorbell/dbrec are STG.E[.64].STRONG.SYS behind a
        # MEMBAR.ALL.SYS (mgda), or generic-space ST.E.STRONG (nvshmem
        # inlined); the RDC ABI path shows CALL.ABS.NOINC instead.
        n_strong = len(re.findall(r"ST\w*\.E\S*\.STRONG", body))
        bigger = body.count("\n") > none_body.count("\n") + 8
        if b.endswith("_372p"):
            # P2P-only control: its put is a P2P store path with no doorbell
            # by construction; the gate only asks that the path survived.
            ok = bigger
        else:
            ok = bigger and (n_call > 0 or (n_membar > 0 and n_strong > 0))
        gate.append([b, m.group(1), m.group(2), str(n_call), str(n_membar),
                     str(n_strong), str(body.count("\n")),
                     str(none_body.count("\n")), "PASS" if ok else "FAIL"])
        if not ok: fails += 1
with open(f"{out}/sass_gate.csv", "w") as f:
    f.write("binary,nlive,work,calls,membars,strong_stores,dormant_sass_lines,"
            "none_sass_lines,gate\n")
    for r in gate: f.write(",".join(r) + "\n")
print(f"[capture] sass_gate.csv: {len(gate)} dormant kernels, {fails} FAIL")
sys.exit(1 if fails else 0)
EOF
rc=$?

# ---- DeepEP shipped-kernel anchors ----
python3 - "$OUT" "$DEEPEP" <<'EOF'
import re, subprocess, sys, glob, os
out, deepep = sys.argv[1], sys.argv[2]
objs = glob.glob(f"{deepep}/build/temp*/csrc/kernels/legacy/internode*.o")
rows = []
for o in objs:
    text = subprocess.run(["cuobjdump", "-res-usage", o],
                          capture_output=True, text=True).stdout
    cur = None
    for line in text.splitlines():
        m = re.match(r"\s*Function (\S+):", line)
        if m: cur = m.group(1); continue
        if cur and "REG:" in line:
            d = dict(re.findall(r"(\w+(?:\[\d\])?):(\d+)", line))
            dem = subprocess.run(["c++filt", cur], capture_output=True,
                                 text=True).stdout.strip()
            short = dem.split("(")[0].split("<")[0]
            if any(k in short for k in ("dispatch", "combine")):
                rows.append([os.path.basename(o), short.split("::")[-1],
                             d.get("REG", "0"), d.get("STACK", "0"),
                             d.get("LOCAL", "0"), d.get("SHARED", "0"),
                             "1", "0"])
            cur = None
with open(f"{out}/deepep_anchors.csv", "w") as f:
    f.write("# shipped DeepEP objects: NVSHMEM 3.4.5 wheel + NCCL 2.30.7,\n")
    f.write("# DeepEP's own flags (-rdc=true --register-usage-level=10).\n")
    f.write("object,kernel,regs,stack,lmem,smem,anchor,causal\n")
    for r in rows: f.write(",".join(r) + "\n")
print(f"[capture] deepep_anchors.csv: {len(rows)} dispatch/combine rows")
EOF

exit $rc
