#!/usr/bin/env python3
"""R0: local reanalysis of the archived
resident-cost matrix and the DeepEP static ablation. Explicit paths only.

  python3 analyze_regcost_review.py \
      --regcost results/regcost/20260911T013855Z \
      --deepep  results/deepep_causal/20260903T175557Z \
      --out     results/regcost_review/<stamp>/r0_reanalysis

Writes into --out:
  dyn_paired.csv        per cell: per-repeat ms, paired ratio vs the NET=none
                        sibling of the same repeat, median/min/max of the paired
                        ratios, registers, theoretical blocks, PEAK observed
                        concurrent blocks (max over SMs and repeats), lmem.
  static_by_kernel.csv  stack frame, local memory, per-TU spill bytes, SASS
                        gate columns: three different quantities, kept apart.
  claims.md             the claim-to-cell table, recomputed.
  deepep_resources.csv  every DeepEP instantiation (legacy LL, legacy HT, GIN)
                        with intact/stub regs, stack, spill, SASS count, block
                        capacity and the deltas.
  deepep_selected.md    the selected + counterexample rows for tab:deepep.
  fig4_alt.pdf/.png     alternative resident-cost figure: compute and streaming dormant
                        throughput vs pressure (x = nlive), residency
                        annotations, capped points hollow, no persistent
                        curves, no DeepEP markers.
"""
import argparse, csv, re, collections, glob, os, statistics as st, sys

ap = argparse.ArgumentParser()
ap.add_argument("--regcost", required=True)
ap.add_argument("--deepep", required=True)
ap.add_argument("--out", required=True)
a = ap.parse_args()
os.makedirs(a.out, exist_ok=True)

def rd(path, skip_comments=True):
    with open(path) as f:
        lines = [l for l in f if l.strip() and not (skip_comments and l.startswith("#"))]
    return list(csv.DictReader(lines))

# ---------------------------------------------------------------- dynamic --
runs = collections.defaultdict(dict)   # key -> rep -> row
for fn in sorted(glob.glob(os.path.join(a.regcost, "run_*_rep*.csv"))):
    rep = int(fn.rsplit("rep", 1)[1].split(".")[0])
    for r in rd(fn):
        if r.get("run") != "run" or r.get("nlive") == "nlive":
            continue
        k = (r["build"], r["work"], r["net"], int(r["nlive"]), int(r["tpb"]))
        runs[k][rep] = r

def cell(build, work, net, nlive, tpb):
    return runs.get((build, work, net, nlive, tpb), {})

paired = []
for k, reps in sorted(runs.items()):
    build, work, net, nlive, tpb = k
    none = cell(build, work, "none", nlive, tpb)
    ratios, ms, mets = [], [], []
    for rep, r in sorted(reps.items()):
        m = float(r["ms"]); ms.append(m); mets.append(float(r["metric"]))
        n = none.get(rep)
        if n and m > 0 and float(n["ms"]) > 0:
            ratios.append(float(n["ms"]) / m)   # >1 = faster than none
    r0 = next(iter(reps.values()))
    paired.append({
        "build": build, "work": work, "net": net, "nlive": nlive, "tpb": tpb,
        "grid": r0["grid"], "regs": r0["regs"], "lmem_bytes": r0["lmem_bytes"],
        "blocks_theor": r0["blocks_theor"],
        "peak_blocks_per_sm": max(int(r["blocks_achieved"]) for r in reps.values()),
        "reps": len(reps),
        "ms_per_rep": ";".join(f"{x:.4f}" for x in ms),
        "ms_med": f"{st.median(ms):.4f}",
        "metric_med": f"{st.median(mets):.2f}",
        "paired_ratio_per_rep": ";".join(f"{x:.4f}" for x in ratios),
        "paired_ratio_med": f"{st.median(ratios):.4f}" if ratios else "",
        "paired_ratio_min": f"{min(ratios):.4f}" if ratios else "",
        "paired_ratio_max": f"{max(ratios):.4f}" if ratios else "",
        "valid_min": min(int(r["valid"]) for r in reps.values()),
        "launchable": int(int(r0["blocks_theor"]) > 0),
    })
with open(os.path.join(a.out, "dyn_paired.csv"), "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(paired[0].keys())); w.writeheader(); w.writerows(paired)
P = {(p["build"], p["work"], p["net"], p["nlive"], p["tpb"]): p for p in paired}
print(f"[r0] dyn_paired.csv: {len(paired)} cells")

# ----------------------------------------------------------------- static --
stat = {}
for r in rd(os.path.join(a.regcost, "static_resources.csv")):
    if not r.get("nlive"):
        continue
    stat[(r["tag"], r["work"], r["net"], int(r["nlive"]))] = r
spill = {}
# spills.csv function names contain commas (template args): parse by hand
for line in open(os.path.join(a.regcost, "spills.csv")):
    line = line.strip()
    if not line or line.startswith("binary,"):
        continue
    binary, rest = line.split(",", 1)
    fn, st_b, ld_b = rest.rsplit(",", 2)
    m = re.search(r"k_regcost<(\d+),\s*(\d+),\s*(\d+)>", fn)
    if not m:
        continue
    nl, wk, nt = int(m.group(1)), ["compute", "stream", "persist"][int(m.group(2))], \
        ["none", "dormant", "live", "livecq"][int(m.group(3))]
    spill[(binary.split("_", 1)[1], wk, nt, nl)] = (int(st_b), int(ld_b))
gate = {}
for r in rd(os.path.join(a.regcost, "sass_gate.csv")):
    wk = ["compute", "stream", "persist"][int(r["work"])]
    gate[(r["binary"].split("_", 1)[1], wk, int(r["nlive"]))] = r
rows = []
for k, r in sorted(stat.items()):
    tag, wk, nt, nl = k
    sp = spill.get(k, ("", ""))
    g = gate.get((tag, wk, nl), {}) if nt == "dormant" else {}
    rows.append({"tag": tag, "work": wk, "net": nt, "nlive": nl, "regs": r["regs"],
                 "stack_frame_bytes": r["stack"], "local_mem_bytes": r["lmem"],
                 "spill_store_bytes_perTU": sp[0], "spill_load_bytes_perTU": sp[1],
                 "sass_lines_dormant": g.get("dormant_sass_lines", ""),
                 "sass_lines_none": g.get("none_sass_lines", ""),
                 "gate": g.get("gate", "")})
with open(os.path.join(a.out, "static_by_kernel.csv"), "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0].keys())); w.writeheader(); w.writerows(rows)
print(f"[r0] static_by_kernel.csv: {len(rows)} kernels")

# ----------------------------------------------------------------- claims --
def pr(build, work, net, nl, tpb=256):
    p = P.get((build, work, net, nl, tpb))
    return p["paired_ratio_med"] if p and p["paired_ratio_med"] else "n/a"
def regs(build, work, net, nl, tpb=256):
    p = P.get((build, work, net, nl, tpb)); return p["regs"] if p else "n/a"
def bt(build, work, net, nl, tpb=256):
    p = P.get((build, work, net, nl, tpb)); return f'{p["blocks_theor"]}/{p["peak_blocks_per_sm"]}' if p else "n/a"
def ms(build, work, net, nl, tpb=256):
    p = P.get((build, work, net, nl, tpb)); return p["ms_med"] if p else "n/a"
def spl(tag, work, net, nl):
    s = spill.get((tag, work, net, nl)); return f"{s[0]}/{s[1]}" if s else "n/a"

L = []
L.append("# Claim-to-cell table (recomputed from the September 11 CSVs)\n")
L.append(f"Source: `{a.regcost}` (paired ratio = ms(none)/ms(variant) within one repeat; median of 3). "
         "`blocks` = theoretical / peak observed concurrent per SM. `spill` = per-TU ptxas store/load bytes.\n")
L.append("| # | Cell | Recomputed | Earlier statement | Verdict |")
L.append("|---|---|---|---|---|")
def row(n, cellname, recomputed, statement, verdict):
    L.append(f"| {n} | {cellname} | {recomputed} | {statement} | {verdict} |")
row(1, "mini-gda compute nlive=8 (23 regs), 256 thr, dormant",
    f"ratio {pr('mgda','compute','dormant',8)}, regs {regs('mgda','compute','none',8)}->{regs('mgda','compute','dormant',8)}, blocks {bt('mgda','compute','none',8)}->{bt('mgda','compute','dormant',8)}, kernel {ms('mgda','compute','none',8)} ms",
    "11% loss 8->6 blocks; RDC keeps 98% at 4 blocks, inlined 89% at 3",
    f"RDC {pr('372r','compute','dormant',8)} at {bt('372r','compute','dormant',8)}; inlined {pr('372i','compute','dormant',8)} at {bt('372i','compute','dormant',8)}: loss not explained by block count; short kernel; cause unresolved")
row(2, "mini-gda stream nlive=16 / 48, 256 thr, dormant",
    f"{pr('mgda','stream','dormant',16)} (blocks {bt('mgda','stream','none',16)}->{bt('mgda','stream','dormant',16)}); {pr('mgda','stream','dormant',48)} (blocks {bt('mgda','stream','none',48)}->{bt('mgda','stream','dormant',48)})",
    "27% loss 8->5 blocks (nlive=16); 23% loss 4->3 (nlive=48)", "confirmed; use as the residency example")
row(3, "compute nlive=160, 256 thr, dormant",
    f"RDC {pr('372r','compute','dormant',160)} (spill {spl('372r','compute','dormant',160)}); inlined {pr('372i','compute','dormant',160)} (spill {spl('372i','compute','dormant',160)}); GDAKI {pr('gin231','compute','dormant',160)}",
    "RDC retains 14.8%, inlined ~100%: inlining can postpone severe spilling", "confirmed")
row(4, "compute nlive=224, 256 thr, dormant",
    f"RDC {pr('372r','compute','dormant',224)}; inlined {pr('372i','compute','dormant',224)}; GDAKI {pr('gin231','compute','dormant',224)}; mini-gda {pr('mgda','compute','dormant',224)}",
    "RDC 7.9%, inlined 25.0%, GDAKI 48.8%: inlining does not eliminate high-pressure costs", "confirmed")
row(5, "stream nlive=16, 256 thr, dormant",
    f"RDC {pr('372r','stream','dormant',16)} (regs {regs('372r','stream','none',16)}->{regs('372r','stream','dormant',16)}, blocks {bt('372r','stream','dormant',16)}); inlined {pr('372i','stream','dormant',16)} (regs ->{regs('372i','stream','dormant',16)}, blocks {bt('372i','stream','dormant',16)})",
    "RDC ~100%, inlined 60.2%: inlining is not an unconditional improvement", "confirmed")
row(6, "compute nlive=8, 256 thr, LIVE (one put per CTA after the workload)",
    f"RDC {pr('372r','compute','live',8)}, inlined {pr('372i','compute','live',8)}, GDAKI {pr('gin231','compute','live',8)} vs dormant {pr('372r','compute','dormant',8)}/{pr('372i','compute','dormant',8)}/{pr('gin231','compute','dormant',8)}; kernel {ms('372r','compute','none',8)} ms",
    "0.54/0.63/0.67 live vs 0.98/0.89/0.98 dormant", "confirmed; one issue amortized over a 1.4 ms kernel, motivates the seam experiment")
row(7, "compute nlive>=16, live vs dormant",
    "RDC: " + ", ".join(f"{nl}:{pr('372r','compute','live',nl)}/{pr('372r','compute','dormant',nl)}" for nl in (16,24,32,48)) +
    "; inlined: " + ", ".join(f"{nl}:{pr('372i','compute','live',nl)}/{pr('372i','compute','dormant',nl)}" for nl in (16,24,32,48)) +
    "; GDAKI: " + ", ".join(f"{nl}:{pr('gin231','compute','live',nl)}/{pr('gin231','compute','dormant',nl)}" for nl in (16,24,32,48)),
    "within 1-2% for every library path",
    "**NOT for GDAKI**: live 0.89 at nlive=16 and 0.79 at nlive=24 against dormant 1.00; NVSHMEM paths confirmed")
row(8, "GDAKI stream / persist, nlive=16..96, live",
    "stream: " + ", ".join(f"{nl}:{pr('gin231','stream','live',nl)}" for nl in (16,48,96)) +
    "; persist: " + ", ".join(f"{nl}:{pr('gin231','persist','live',nl)}" for nl in (16,48,96)) +
    " (dormant stream " + ", ".join(pr('gin231','stream','dormant',nl) for nl in (16,48,96)) + ")",
    "0.21-0.45 (stream), 0.17-0.32 (persist) vs 0.51-0.60 dormant",
    "confirmed in kind (persist rows are confounded by residency-scaled work; iters_eff bound applies)")
row(9, "persistent workload, dormant, all builds",
    "; ".join(f"{b}:{pr(b,'persist','dormant',16)}/{pr(b,'persist','dormant',48)}" for b in ('mgda','372r','372i','gin231')) + " (nlive 16/48)",
    "work_items = grid*64 scales with residency: ratios above 1 are an artifact",
    "confirmed: exclude persistent curves from the primary claim")
row(10, "compute baseline 23 regs: P2P-only dormant build",
    "see attrs_372p.csv: " + ("; ".join(f"{r['net']}={r['regs']}" for r in rd(os.path.join(a.regcost,'attrs_372p.csv')) if r['work']=='compute' and r['nlive']=='8' and r['tpb']=='256')),
    "P2P-only dormant 44 registers; normal RDC 52", "confirmed from attrs")
row(11, "tpb=512 launch failures (blocks_theor=0)",
    "; ".join(f"{b}: first unlaunchable nlive=" + str(min([p['nlive'] for p in paired if p['build']==b and p['work']=='compute' and p['net']=='dormant' and p['tpb']==512 and not p['launchable']] or ['none'])) for b in ('mgda','372r','372i','gin231')),
    "some 512-thread variants cannot launch", "confirmed; RDC from nlive=64 (baseline 78 regs), inlined 64, GDAKI 80, mini-gda 128")
row(12, "capped baselines (255 regs) at nlive>=160",
    "baseline regs at nlive 128/160/192/224: " + "/".join(regs('372r','compute','none',nl) for nl in (128,160,192,224)),
    "keep nlive as the pressure identifier; no vertical line at x=255", "confirmed: x axis must be nlive")
L.append("")
L.append("Instrument notes carried into every table: `peak_blocks_per_sm` is the maximum simultaneous block count seen on any SM across warmup and timed launches, "
         "not an average achieved occupancy. Library dormant paths include completion (NVSHMEM PE-wide quiet, GDAKI context flush); mini-gda includes submission only. "
         "Library builds target sm_90 with -rdc (372r), device inlining (372i) or the NCCL device API (gin231); mini-gda targets sm_90a. Disclosed, not controlled.\n")
with open(os.path.join(a.out, "claims.md"), "w") as f:
    f.write("\n".join(L))
print("[r0] claims.md written")

# ----------------------------------------------------------------- DeepEP --
D = os.path.join(a.deepep, "static")
drows = []
def cap(threads, regs):
    # H100/H200: 65536 regs/SM, allocation granularity 8 regs/thread, warp granularity 256 regs
    if regs == 0: return 0
    per_thread = ((regs + 7) // 8) * 8
    per_warp = ((per_thread * 32 + 255) // 256) * 256
    per_block = per_warp * (threads // 32)
    return min(65536 // per_block, 2048 // threads, 32)
for fn, stack in (("legacy_ll_causal.csv", "legacy-LL"), ("legacy_ht_causal.csv", "legacy-HT")):
    for r in rd(os.path.join(D, fn)):
        th = int(r["block_threads"]); ir, sr = int(r["intact_regs"]), int(r["stub_regs"])
        ii, si = int(r["intact_instr"]), int(r["stub_instr"])
        drows.append({"stack": stack, "kernel": r["kernel"], "tmpl": r["tmpl"], "threads": th,
                      "intact_regs": ir, "stub_regs": sr, "d_regs": ir - sr,
                      "intact_stack": r["intact_stack"], "stub_stack": r["stub_stack"],
                      "intact_spill_st": r["intact_spill_st"], "stub_spill_st": r["stub_spill_st"],
                      "intact_instr": ii, "stub_instr": si, "d_instr": ii - si,
                      "d_instr_pct": f"{100.0*(ii-si)/ii:.1f}" if ii else "",
                      "cap_intact": r["intact_blocks_per_sm"], "cap_stub": r["stub_blocks_per_sm"],
                      "cap_recomputed_intact": cap(th, ir), "cap_recomputed_stub": cap(th, sr),
                      "cap_changes": int(r["intact_blocks_per_sm"] != r["stub_blocks_per_sm"]),
                      "nolb_intact_regs": r.get("nolb_intact_regs", ""), "nolb_stub_regs": r.get("nolb_stub_regs", ""),
                      "set": ""})
for r in rd(os.path.join(D, "gin_causal.csv")):
    th = int(r["block_threads"]); ir, sr = int(r["intact_regs"]), int(r["stub_regs"])
    ii, si = int(r["intact_instr"]), int(r["stub_instr"])
    drows.append({"stack": "GIN", "kernel": r["impl"], "tmpl": r["tmpl"], "threads": th,
                  "intact_regs": ir, "stub_regs": sr, "d_regs": ir - sr,
                  "intact_stack": r["intact_stack"], "stub_stack": r["stub_stack"],
                  "intact_spill_st": r["intact_spill_st"], "stub_spill_st": r["stub_spill_st"],
                  "intact_instr": ii, "stub_instr": si, "d_instr": ii - si,
                  "d_instr_pct": f"{100.0*(ii-si)/ii:.1f}" if ii else "",
                  "cap_intact": r["intact_blocks_per_sm"], "cap_stub": r["stub_blocks_per_sm"],
                  "cap_recomputed_intact": cap(th, ir), "cap_recomputed_stub": cap(th, sr),
                  "cap_changes": int(r["intact_blocks_per_sm"] != r["stub_blocks_per_sm"]),
                  "nolb_intact_regs": "", "nolb_stub_regs": "", "set": r["set"]})
with open(os.path.join(a.out, "deepep_resources.csv"), "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(drows[0].keys())); w.writeheader(); w.writerows(drows)
print(f"[r0] deepep_resources.csv: {len(drows)} instantiations")

M = []
M.append("# DeepEP static ablation: selected rows, counterexamples, coverage\n")
M.append(f"Source: `{D}`. Deltas are intact minus stub. SASS counts are whole-kernel static instruction counts (cold assert/printf paths included), not executed counts.\n")
gin_cap = [d for d in drows if d["stack"] == "GIN" and d["cap_changes"]]
M.append(f"GIN instantiations with a calculated block-capacity change: {len(gin_cap)} of {sum(1 for d in drows if d['stack']=='GIN')}; "
         f"block sizes among them: {sorted(set(d['threads'] for d in gin_cap))}.\n")
M.append("| stack | kernel | threads | regs intact (delta) | stack B intact (delta) | spill st intact/stub | SASS intact (delta %) | cap intact->stub |")
M.append("|---|---|---|---|---|---|---|---|")
def drow(d, note=""):
    M.append(f"| {d['stack']} | {d['kernel']}{' ' + note if note else ''} | {d['threads']} | {d['intact_regs']} ({d['d_regs']:+d}) | "
             f"{d['intact_stack']} ({int(d['intact_stack'] or 0) - int(d['stub_stack'] or 0):+d}) | {d['intact_spill_st']}/{d['stub_spill_st']} | "
             f"{d['intact_instr']} ({d['d_instr_pct']}%) | {d['cap_intact']}->{d['cap_stub']} |")
def find(stack, kernel, tmpl_sub, threads=None):
    for d in drows:
        if d["stack"] == stack and d["kernel"] == kernel and tmpl_sub in d["tmpl"] and (threads is None or d["threads"] == threads):
            return d
M.append("| **selected (paper table)** |")
for st_, k, t, th, note in (("legacy-LL", "dispatch", "true;false;7168", 1024, "fp8 7168 (timed instantiation)"),
                             ("legacy-LL", "combine", "false;7168;11;4", 1024, "bf16 7168 (timed instantiation)"),
                             ("legacy-HT", "dispatch", "", 512, "2 RDMA ranks")):
    cands = [d for d in drows if d["stack"] == st_ and d["kernel"] == k and t in d["tmpl"] and d["threads"] == th]
    if st_ == "legacy-HT":
        cands = [d for d in cands if ";2;" in d["tmpl"] or d["tmpl"].split(";")[-3:-1] == ["2"]]
    for d in cands[:2]:
        drow(d, note)
for d in [d for d in drows if d["stack"] == "GIN" and d["set"].startswith("run") and d["kernel"] in ("hybrid_dispatch", "dispatch")][:3]:
    drow(d, "run-20260903 set")
M.append("| **counterexamples / coverage** |")
for d in [d for d in drows if d["stack"] == "legacy-HT" and d["kernel"] == "combine" and d["threads"] == 800][:1]:
    drow(d, "stub spills MORE than intact")
for d in gin_cap:
    drow(d, f"capacity changes ({d['set']})")
M.append("")
M.append("Residency statement for the timed LL kernels: 960 threads x 64 registers = 61,440 registers per block on a 65,536-register SM, so a second block cannot fit in either build. "
         "That is a resource fact, not a measured achieved occupancy.\n")
with open(os.path.join(a.out, "deepep_selected.md"), "w") as f:
    f.write("\n".join(M))
print("[r0] deepep_selected.md written")

# ----------------------------------------------------------------- figure --
try:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
except ImportError:
    print("[r0] matplotlib missing: figure skipped"); sys.exit(0)
COL = {"372r": "#1f5fbf", "372i": "#e07b00", "gin231": "#7b3fbf", "mgda": "#0f9d8a"}
LAB = {"372r": "NVSHMEM -rdc", "372i": "NVSHMEM inlined", "gin231": "GIN GDAKI", "mgda": "mini-gda"}
fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.5))
for ax, work in zip(axes, ("compute", "stream")):
    for tag in ("372r", "372i", "gin231", "mgda"):
        pts = sorted([p for p in paired if p["build"] == tag and p["work"] == work and p["net"] == "dormant"
                      and p["tpb"] == 256 and p["paired_ratio_med"]], key=lambda p: p["nlive"])
        x = [p["nlive"] for p in pts]; y = [float(p["paired_ratio_med"]) for p in pts]
        lo = [y_ - float(p["paired_ratio_min"]) for y_, p in zip(y, pts)]
        hi = [float(p["paired_ratio_max"]) - y_ for y_, p in zip(y, pts)]
        ax.errorbar(x, y, yerr=[lo, hi], color=COL[tag], linewidth=1.0, capsize=1.5, label=LAB[tag], zorder=3)
        for p in pts:
            capped = int(P[(tag, work, "none", p["nlive"], 256)]["regs"]) >= 255
            ax.plot(p["nlive"], float(p["paired_ratio_med"]), marker="o", markersize=3.2,
                    markerfacecolor="white" if capped else COL[tag], markeredgecolor=COL[tag], zorder=4)
            bn = P[(tag, work, "none", p["nlive"], 256)]["blocks_theor"]
            if bn != p["blocks_theor"] and tag in ("372r", "mgda"):
                ax.annotate(f"{bn}→{p['blocks_theor']}", (p["nlive"], float(p["paired_ratio_med"])),
                            textcoords="offset points", xytext=(0, -9 if tag == "372r" else 5),
                            fontsize=5.5, ha="center", color=COL[tag])
    ax.axhline(1.0, color="0.5", linewidth=0.7, zorder=1)
    ax.set_xlabel("live values per thread (nlive); hollow = baseline capped at 255 regs")
    ax.set_ylabel("throughput vs no-communication kernel")
    ax.set_ylim(0, 1.15); ax.set_title(f"dormant path, {work} caller, 256-thread blocks", fontsize=8)
    ax.tick_params(labelsize=7); ax.xaxis.label.set_size(6.5); ax.yaxis.label.set_size(6.5)
axes[0].legend(fontsize=6, loc="lower left")
fig.tight_layout()
fig.savefig(os.path.join(a.out, "fig4_alt.pdf")); fig.savefig(os.path.join(a.out, "fig4_alt.png"), dpi=200)
print("[r0] fig4_alt.pdf/.png written (annotations: theoretical blocks none->dormant for -rdc and mini-gda)")
