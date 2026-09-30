#!/usr/bin/env python3
"""report_sec432.py --stamp <results/sec432_validation/STAMP>

Builds <stamp>/analysis/summary_tables.md from analyze_sec432.py outputs
(cells.csv, paired.csv, old_vs_new.csv, pc.csv) and the run logs. Numbers are
throughput losses in percent (100 * (1 - ratio)), median over paired passes,
with the min..max over passes and the verdict against the control bound.
"""
import argparse, collections, csv, glob, os, re, statistics as st

ap = argparse.ArgumentParser()
ap.add_argument("--stamp", required=True)
a = ap.parse_args()
A = os.path.join(a.stamp, "analysis")
cells = list(csv.DictReader(open(os.path.join(A, "cells.csv"))))
paired = list(csv.DictReader(open(os.path.join(A, "paired.csv"))))
ov = list(csv.DictReader(open(os.path.join(A, "old_vs_new.csv")))) if os.path.exists(os.path.join(A, "old_vs_new.csv")) else []
pcs = list(csv.DictReader(open(os.path.join(A, "pc.csv")))) if os.path.exists(os.path.join(A, "pc.csv")) else []

IMPL = {"minigda": "mini-gda", "mproxy": "mini-proxy", "gin": "GDAKI", "nvshmem_rdc": "NVSHMEM -rdc", "nvshmem_inl": "NVSHMEM inlined"}
def iname(impl, build):
    if impl == "nvshmem":
        return "NVSHMEM -rdc" if build.startswith("372r") else "NVSHMEM inlined"
    return IMPL.get(impl, impl)
ORDER = ["mini-gda", "mini-proxy", "NVSHMEM -rdc", "NVSHMEM inlined", "GDAKI"]

P = {}
for p in paired:
    P[(p["tag"], p["sub"], p["impl"], p["flavor"], p["opt"], p["caller"], p["bytes"], p["nev"], p["comparison"])] = p
builds = {}
for c in cells:
    builds[(c["tag"], c["impl"], c["flavor"], c["opt"])] = c["build"]

def loss(tag, sub, impl, flavor, opt, caller, b, nev, comp, show_verdict=True):
    p = P.get((tag, sub, impl, flavor, opt, caller, str(b), str(nev), comp))
    if not p:
        return "–"
    lo, hi = (1 - float(p["ratio_max"])) * 100, (1 - float(p["ratio_min"])) * 100
    v = p["verdict"]
    mark = "" if v == "RESOLVED" else " (u)" if v == "UNRESOLVED" else " (INVALID)" if v == "INVALID" else ""
    s = f"{float(p['loss_pct_med']):.1f}"
    if p["passes"] != "1":
        s += f" [{lo:.1f}..{hi:.1f}]"
    return s + (mark if show_verdict else "")

def impls(tag):
    seen = {}
    for c in cells:
        if c["tag"] == tag:
            seen[(c["impl"], c["build"].split("-")[0] if c["impl"].startswith("nvshmem") else "")] = c["impl"]
    out = []
    for (impl, b), _ in seen.items():
        out.append((iname(impl, b + "-"), impl, b))
    return sorted(set(out), key=lambda x: ORDER.index(x[0]) if x[0] in ORDER else 9)

def rows_for(tag, sub=""):
    """(label, impl, flavor, opt) for every series of a tag"""
    s = sorted({(iname(c["impl"], c["build"]), c["impl"], c["flavor"], c["opt"], c["build"]) for c in cells
                if c["tag"] == tag and c["sub"] == sub})
    return sorted(s, key=lambda x: (ORDER.index(x[0]) if x[0] in ORDER else 9, x[3], x[2]))

def resources(tag, impl, build, flavor, opt, caller):
    rs = {(c["sstate"]): (c["regs"], c["blocks_theor"], c["peak_blocks"]) for c in cells
          if c["tag"] == tag and c["impl"] == impl and c["build"] == build and c["flavor"] == flavor and c["opt"] == opt
          and c["caller"] == caller and c["split"] == "1"}
    ab, pr = rs.get("absent"), rs.get("dormant")
    if not pr:
        return "–"
    return f"{ab[0] if ab else '?'}→{pr[0]} regs, {ab[1] if ab else '?'}→{pr[1]} blk" if ab else f"{pr[0]} regs, {pr[1]} blk"

L = ["# Kernel-cost (seam) validation — summary tables", "",
     "Losses in % of useful-work throughput: 100·(1 − ms_ref/ms_var), median of three paired passes "
     "(each pass: median of 15 timed launches), [min..max over passes]. `(u)` = not distinguishable from the "
     "control bound (nev=0 same-binary deviation of that series, ≥0.2 %); `(INVALID)` = a cell failed a gate. "
     "Negative = faster.", ""]

tags = sorted({c["tag"] for c in cells})
V = collections.Counter((c["tag"], c["valid"]) for c in cells)
L.append("## Validation")
L.append("| stage | cells | valid |\n|---|---|---|")
for t in tags:
    L.append(f"| {t} | {V[(t, '1')] + V[(t, '0')]} | {V[(t, '1')]} |")
stalls = 0
for lg in glob.glob(os.path.join(a.stamp, "logs", "run_*.log")):
    stalls += sum(1 for l in open(lg) if l.startswith("### STALL"))
L.append(f"\nsrun start-up stalls killed and retried: {stalls}.\n")

for tag in [t for t in ("core",) if t in tags]:
    for caller, cname in (("c8", "compute, 8 live values"), ("s16", "streaming, 16 live values")):
        L.append(f"## Fig. 19 analogue — {cname}, 8 B, 16 transfers per block (losses vs absent)")
        L.append("| path | flavor | opt | resources absent→present | dormant | active | wait |\n|---|---|---|---|---|---|---|")
        for lab, impl, fl, opt, build in rows_for(tag):
            L.append(f"| {lab} | {fl} | {opt} | {resources(tag, impl, build, fl, opt, caller)} | "
                     f"{loss(tag, '', impl, fl, opt, caller, 8, 16, 'dormant_vs_absent')} | "
                     f"{loss(tag, '', impl, fl, opt, caller, 8, 16, 'active_vs_absent')} | "
                     f"{loss(tag, '', impl, fl, opt, caller, 8, 16, 'wait_vs_absent')} |")
        L.append("")
        L.append(f"### Decomposition — {cname}, 8 B")
        L.append("| path | flavor | opt | nev | dormant/absent | empty/dormant | active/empty | active/empty +drain | wait/active | wait/active +drain | active/dormant (r2_seam axis) |")
        L.append("|---|---|---|---|---|---|---|---|---|---|---|")
        for lab, impl, fl, opt, build in rows_for(tag):
            for nev in (4, 16):
                L.append(f"| {lab} | {fl} | {opt} | {nev} | " + " | ".join(
                    loss(tag, '', impl, fl, opt, caller, 8, nev, c) for c in
                    ("dormant_vs_absent", "empty_vs_dormant", "active_vs_empty", "active_vs_empty_withdrain",
                     "wait_vs_active", "wait_vs_active_withdrain", "active_vs_dormant")) + " |")
        L.append("")
        L.append(f"### nev=0 controls and occupancy — {cname}")
        L.append("| path | flavor | opt | active/dormant nev0 | wait/dormant nev0 | split2/absent | split4/absent | dormant/split2 (nev16) | dormant/split4 (nev16) |")
        L.append("|---|---|---|---|---|---|---|---|---|")
        for lab, impl, fl, opt, build in rows_for(tag):
            if opt != "O3":
                continue
            L.append(f"| {lab} | {fl} | {opt} | {loss(tag, '', impl, fl, opt, caller, 8, 0, 'active_vs_dormant', False)} | "
                     f"{loss(tag, '', impl, fl, opt, caller, 8, 0, 'wait_vs_empty', False)} | "
                     f"{loss(tag, '', impl, fl, opt, caller, 8, 16, 'split2_vs_absent')} | "
                     f"{loss(tag, '', impl, fl, opt, caller, 8, 16, 'split4_vs_absent')} | "
                     f"{loss(tag, '', impl, fl, opt, caller, 8, 16, 'dormant_vs_split2')} | "
                     f"{loss(tag, '', impl, fl, opt, caller, 8, 16, 'dormant_vs_split4')} |")
        L.append("")
    L.append("## Instrumentation and compiler-flag controls (8 B, nev 16): lean/inst and O2/O3 ratios as losses of the second build")
    L.append("| path | caller | state | lean vs inst (O3) | O2 vs O3 (inst) |\n|---|---|---|---|---|")
    for p in paired:
        if p["tag"] == tag and p["flavor"] == "pair" and p["nev"] == "16":
            comp, stt = p["comparison"].split(":")
            if comp == "lean_vs_inst_O3":
                o2 = P.get((p["tag"], p["sub"], p["impl"], "pair", "pair", p["caller"], p["bytes"], "16", "O2_vs_O3_inst:" + stt))
                lab = iname(p["impl"], builds.get((tag, p["impl"], "inst", "O3"), ""))
                L.append(f"| {lab} | {p['caller']} | {stt} | {float(p['loss_pct_med']):.2f} [{(1-float(p['ratio_max']))*100:.2f}..{(1-float(p['ratio_min']))*100:.2f}] ({p['verdict'][0]}) | "
                         f"{(f'{float(o2['loss_pct_med']):.2f} ({o2['verdict'][0]})') if o2 else '–'} |")
    L.append("")
    L.append("## mini-proxy signaling (8 B)")
    L.append("| flavor | opt | caller | nev | active_sig64 vs matched active | wait vs matched active | wait vs active_sig64 (r2_seam policy) |\n|---|---|---|---|---|---|---|")
    for lab, impl, fl, opt, build in rows_for(tag):
        if impl != "mproxy":
            continue
        for caller in ("c8", "s16"):
            for nev in (4, 16):
                L.append(f"| {fl} | {opt} | {caller} | {nev} | {loss(tag, '', impl, fl, opt, caller, 8, nev, 'sig64_vs_active')} | "
                         f"{loss(tag, '', impl, fl, opt, caller, 8, nev, 'wait_vs_active')} | {loss(tag, '', impl, fl, opt, caller, 8, nev, 'wait_vs_sig64')} |")
    L.append("")

if "kib7" in tags:
    L.append("## 7 KiB payload")
    L.append("| path | flavor | caller | nev | empty/dormant | active/empty | wait/active | wait/active +drain | 8 B active/empty | 8 B wait/active |")
    L.append("|---|---|---|---|---|---|---|---|---|---|")
    for lab, impl, fl, opt, build in rows_for("kib7"):
        for caller in ("c8", "s16"):
            for nev in (4, 16):
                L.append(f"| {lab} | {fl} | {caller} | {nev} | {loss('kib7', '', impl, fl, opt, caller, 7168, nev, 'empty_vs_dormant')} | "
                         f"{loss('kib7', '', impl, fl, opt, caller, 7168, nev, 'active_vs_empty')} | "
                         f"{loss('kib7', '', impl, fl, opt, caller, 7168, nev, 'wait_vs_active')} | "
                         f"{loss('kib7', '', impl, fl, opt, caller, 7168, nev, 'wait_vs_active_withdrain')} | "
                         f"{loss('core', '', impl, fl, opt, caller, 8, nev, 'active_vs_empty')} | "
                         f"{loss('core', '', impl, fl, opt, caller, 8, nev, 'wait_vs_active')} |")
    L.append("")

if "gctx" in tags:
    L.append("## GDAKI context sharing (8 B): 32 contexts (core) vs one context per CTA (gctx, 528)")
    L.append("| flavor | caller | nev | regs/blocks | active/empty 32 ctx | active/empty 528 ctx | wait/active 32 | wait/active 528 |\n|---|---|---|---|---|---|---|---|")
    for lab, impl, fl, opt, build in rows_for("gctx", "ctx528"):
        for caller in ("c8", "s16"):
            for nev in (4, 16):
                L.append(f"| {fl} | {caller} | {nev} | {resources('core', impl, build, fl, opt, caller)} | "
                         f"{loss('core', '', impl, fl, opt, caller, 8, nev, 'active_vs_empty')} | "
                         f"{loss('gctx', 'ctx528', impl, fl, opt, caller, 8, nev, 'active_vs_empty')} | "
                         f"{loss('core', '', impl, fl, opt, caller, 8, nev, 'wait_vs_active')} | "
                         f"{loss('gctx', 'ctx528', impl, fl, opt, caller, 8, nev, 'wait_vs_active')} |")
    L.append("")

if "queues" in tags:
    L.append("## NVSHMEM queue count (compute, 16 live values, 8 B, 16 transfers)")
    L.append("| path | flavor | RC QPs/PE | dormant/absent | empty/dormant | active/empty | wait/active | wait/active +drain |\n|---|---|---|---|---|---|---|---|")
    for rc in ("rc16", "rc64", "rc528"):
        for lab, impl, fl, opt, build in rows_for("queues", rc):
            L.append(f"| {lab} | {fl} | {rc[2:]} | " + " | ".join(
                loss('queues', rc, impl, fl, opt, 'c16', 8, 16, c) for c in
                ("dormant_vs_absent", "empty_vs_dormant", "active_vs_empty", "wait_vs_active", "wait_vs_active_withdrain")) + " |")
    L.append("")

if pcs:
    L.append("## Producer/consumer case (reported separately; not comparable with the independent-work baseline)")
    L.append("| path | nev | dependent | rank | ms per launch (median of passes) [range] | hash = loopback reference (all passes) | NIC packets xmit (median) |\n|---|---|---|---|---|---|---|")
    G = collections.defaultdict(list)
    for q in pcs:
        G[(q["impl"], q["build"], q["nev"], q["dep"], q["rank"])].append(q)
    dep_hash = {}
    for (impl, build, nev, dep, rank), qs in sorted(G.items()):
        ms = [float(q["ms_med"]) for q in qs]
        ok = all(q["hash_match"] == "1" for q in qs)
        dep_hash[(impl, nev, dep, rank)] = {q["hash"] for q in qs}
        L.append(f"| {iname(impl, build)} | {nev} | {'yes' if dep == '1' else 'no (zeros folded)'} | {rank} | "
                 f"{st.median(ms):.4f} [{min(ms):.4f}..{max(ms):.4f}] | {'yes' if ok else 'NO'} ({len(qs)}) | "
                 f"{int(st.median([int(q['nic0_xpk']) for q in qs]))} |")
    diff = all(dep_hash.get((i, n, '1', r), set()).isdisjoint(dep_hash.get((i, n, '0', r), set()))
               for (i, n, d, r) in dep_hash)
    L.append(f"\nDependency check: dependent and zero-folding outputs differ for every (path, nev, rank): {'yes' if diff else 'NO'}.\n")

if ov:
    L.append("## Old (r2_seam / earlier fig19) vs new (same caller, nev, state)")
    L.append("| path | flavor | opt | caller | nev | quantity | old | new median [range] |\n|---|---|---|---|---|---|---|---|")
    for o in ov:
        if o["opt"] == "O2" or o["tag"] != "core":
            continue
        lab = iname(o["impl"], builds.get((o["tag"], o["impl"], o["flavor"], o["opt"]), ""))
        L.append(f"| {lab} | {o['flavor']} | {o['opt']} | {o['caller']} | {o['nev']} | {o['quantity']} | {o['old']} {o['old_range']} | {o['new_med']} [{o['new_range']}] |")
    L.append("")

open(os.path.join(A, "summary_tables.md"), "w").write("\n".join(L) + "\n")
print(f"wrote {os.path.join(A, 'summary_tables.md')} ({len(L)} lines)")
