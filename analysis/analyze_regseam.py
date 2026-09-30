#!/usr/bin/env python3
"""analyze_regseam.py --in <r2_seam dir> --out <dir>

Reads seam_<leg>_rep<k>.csv (run_regseam.sh) and writes
  seam_cells.csv     one row per (leg, nlive, bytes, nev, variant): per-repeat
                     median-of-launches ms, paired ratios against the same
                     repeat's absent and dormant siblings, post-interval
                     percentiles, spins, work-hash agreement, validity.
  seam_summary.md    the three counterfactual comparisons per leg:
                     dormant vs absent, active vs dormant, active+wait vs active,
                     at every (nlive, bytes, nev); plus per-post cost.
  fig_seam.pdf/.png  throughput vs events per CTA, one panel per payload,
                     four arms, active (solid) and active+wait (dashed),
                     normalized to the same repeat's dormant kernel.
"""
import argparse, csv, glob, os, re, collections, statistics as st, sys

ap = argparse.ArgumentParser()
ap.add_argument("--in", dest="inp", required=True)
ap.add_argument("--out", required=True)
a = ap.parse_args()
os.makedirs(a.out, exist_ok=True)

rows = []
cfg = {}
for fn in sorted(glob.glob(os.path.join(a.inp, "seam_*_rep*.csv"))):
    m = re.match(r"seam_(.+)_rep(\d+)\.csv", os.path.basename(fn))
    leg, rep = m.group(1), int(m.group(2))
    lines = [l for l in open(fn) if l.startswith("seam")]
    for l in lines:
        if l.startswith("seamcfg,"):
            cfg[(leg, rep)] = l.strip(); continue
    hdr = None
    for l in lines:
        if l.startswith("seam,impl"):
            hdr = l.strip().split(","); continue
        if l.startswith("seam,") and hdr:
            r = dict(zip(hdr, l.strip().split(",")))
            r["leg"] = leg; r["rep"] = rep
            r["nlive"] = int(r["nlive"]); r["bytes"] = int(r["bytes"]); r["nev"] = int(r["nev"])
            r["stagger"] = int(r.get("stagger", 0)); r["warpseam"] = int(r.get("warpseam", 0))
            if r.get("work"): r["leg"] = leg + ("" if r["work"] == "compute" else ":" + r["work"])
            ms = [float(x) for x in r["ms_per_launch"].split(";") if x]
            r["ms_list"] = ms; r["ms_med_f"] = st.median(ms) if ms else float("nan")
            rows.append(r)
if not rows:
    print("no rows"); sys.exit(1)

C = collections.defaultdict(dict)   # (leg,nlive,bytes,nev,stagger,variant) -> rep -> row
for r in rows:
    C[(r["leg"], r["nlive"], r["bytes"], r["nev"], r["stagger"], r["warpseam"], r["variant"])][r["rep"]] = r

def ratio(num_key, den_key, rep):
    n = C.get(num_key, {}).get(rep); d = C.get(den_key, {}).get(rep)
    if n and d and n["ms_med_f"] > 0 and d["ms_med_f"] > 0:
        return d["ms_med_f"] / n["ms_med_f"]    # throughput of num relative to den
    return None

out = []
for key, reps in sorted(C.items()):
    leg, nl, by, nev, sg, ws, var = key
    absent = (leg, nl, by, nev, sg, ws, "absent"); dormant = (leg, nl, by, nev, sg, ws, "dormant"); active = (leg, nl, by, nev, sg, ws, "active")
    vs_abs = [ratio(key, absent, rp) for rp in reps]; vs_abs = [x for x in vs_abs if x]
    vs_dor = [ratio(key, dormant, rp) for rp in reps]; vs_dor = [x for x in vs_dor if x]
    vs_act = [ratio(key, active, rp) for rp in reps]; vs_act = [x for x in vs_act if x]
    hashes = {r["work_hash"] for r in reps.values()}
    abs_hashes = {r["work_hash"] for r in C.get(absent, {}).values()}
    r0 = next(iter(reps.values()))
    out.append({
        "leg": leg, "nlive": nl, "bytes": by, "nev": nev, "stagger": sg, "warpseam": ws, "variant": var, "reps": len(reps),
        "regs": r0["regs"], "lmem": r0["lmem_bytes"], "blocks_theor": r0["blocks_theor"],
        "peak_blocks": max(int(r["peak_blocks"]) for r in reps.values()),
        "iters": r0["iters"],
        "ms_med_per_rep": ";".join(f"{r['ms_med_f']:.4f}" for _, r in sorted(reps.items())),
        "ms_med": f"{st.median([r['ms_med_f'] for r in reps.values()]):.4f}",
        "thr_vs_absent_med": f"{st.median(vs_abs):.4f}" if vs_abs else "",
        "thr_vs_absent_min": f"{min(vs_abs):.4f}" if vs_abs else "",
        "thr_vs_absent_max": f"{max(vs_abs):.4f}" if vs_abs else "",
        "thr_vs_dormant_med": f"{st.median(vs_dor):.4f}" if vs_dor else "",
        "thr_vs_dormant_min": f"{min(vs_dor):.4f}" if vs_dor else "",
        "thr_vs_dormant_max": f"{max(vs_dor):.4f}" if vs_dor else "",
        "thr_vs_active_med": f"{st.median(vs_act):.4f}" if vs_act else "",
        "post_ns_p50_med": int(st.median([int(r["post_ns_p50"]) for r in reps.values()])),
        "post_ns_p90_med": int(st.median([int(r["post_ns_p90"]) for r in reps.values()])),
        "post_ns_max_max": max(int(r["post_ns_max"]) for r in reps.values()),
        "spins_p50_med": int(st.median([int(r["spins_p50"]) for r in reps.values()])),
        "spins_max_max": max(int(r["spins_max"]) for r in reps.values()),
        "work_hash_same_as_absent": int(bool(hashes) and hashes == abs_hashes) if abs_hashes else "",
        "valid_min": min(int(r["valid"]) for r in reps.values()),
        "launchable_min": min(int(r["launchable"]) for r in reps.values()),
    })
with open(os.path.join(a.out, "seam_cells.csv"), "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(out[0].keys())); w.writeheader(); w.writerows(out)
O = {(o["leg"], o["nlive"], o["bytes"], o["nev"], o["stagger"], o["warpseam"], o["variant"]): o for o in out}
print(f"[seam] {len(out)} cells")

ORDER = ["mgda", "mproxy", "372r", "372i", "gin231"]
legs = sorted({o["leg"] for o in out}, key=lambda x: (next((i for i, k in enumerate(ORDER) if x.startswith(k)), 9), x))
nls = sorted({o["nlive"] for o in out}); bys = sorted({o["bytes"] for o in out}); nevs = sorted({o["nev"] for o in out}); sgs = sorted({o["stagger"] for o in out}); wss = sorted({o["warpseam"] for o in out}, reverse=True)
L = ["# Seam experiment: three counterfactual comparisons\n",
     "Throughput ratios are ms(reference)/ms(variant) within one repeat (median of launches), median over repeats; "
     "min..max over repeats in brackets. `post` = %globaltimer around one post on the posting thread (ns; p50/p90 over CTAs x events of the last launch, median over repeats). "
     "`hash` = 1 when every variant produced the bit-identical output of the absent kernel.\n"]
for k, v in sorted(cfg.items()):
    L.append(f"- {k}: `{v}`")
L.append("")
for leg in legs:
    L.append(f"\n## {leg}\n")
    L.append("| nlive | regs abs/pres | blocks abs/pres | bytes | nev | sched | seam | dormant vs absent | active vs dormant | active+wait vs active | post p50/p90 ns (active) | post p50/p90 ns (wait) | spins p50/max | hash | valid |")
    L.append("|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|")
    for nl in nls:
        for by in bys:
            for nev in nevs:
              for sg in sgs:
               for ws in wss:
                d = O.get((leg, nl, by, nev, sg, ws, "dormant")); ab = O.get((leg, nl, by, nev, sg, ws, "absent"))
                ac = O.get((leg, nl, by, nev, sg, ws, "active")); aw = O.get((leg, nl, by, nev, sg, ws, "activewait"))
                if not (d and ab): continue
                f = lambda o, k: f"{o[k+'_med']} [{o[k+'_min']}..{o[k+'_max']}]" if o and o.get(k+'_med') else "-"
                L.append(f"| {nl} | {ab['regs']}/{d['regs']} | {ab['blocks_theor']}/{d['blocks_theor']} | {by} | {nev} | {'stagger' if sg else 'sync'} | {'warp' if ws else 'thread'} | "
                         f"{f(d,'thr_vs_absent')} | {f(ac,'thr_vs_dormant')} | {aw['thr_vs_active_med'] if aw and aw['thr_vs_active_med'] else '-'} | "
                         f"{ac['post_ns_p50_med']}/{ac['post_ns_p90_med']} | {aw['post_ns_p50_med'] + '/' + str(aw['post_ns_p90_med']) if False else (str(aw['post_ns_p50_med']) + '/' + str(aw['post_ns_p90_med']) if aw else '-')} | "
                         f"{ac['spins_p50_med']}/{ac['spins_max_max']} | "
                         f"{min(x['work_hash_same_as_absent'] for x in (d, ac, aw) if x and x['work_hash_same_as_absent'] != '') if ac else ''} | "
                         f"{min(x['valid_min'] for x in (ac, aw) if x) if ac else ''} |")
with open(os.path.join(a.out, "seam_summary.md"), "w") as f:
    f.write("\n".join(L))
print("[seam] seam_summary.md written")

try:
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
except ImportError:
    sys.exit(0)
COL0 = {"mgda": "#0f9d8a", "mproxy": "#c0392b", "372r": "#1f5fbf", "372i": "#e07b00", "gin231": "#7b3fbf"}
LAB0 = {"mgda": "mini-gda", "mproxy": "mini-proxy", "372r": "NVSHMEM -rdc", "372i": "NVSHMEM inlined", "gin231": "GIN GDAKI"}
def _base(x): return next((k for k in ORDER if x.startswith(k)), x)
COL = {l: COL0.get(_base(l), "k") for l in legs}
LAB = {l: LAB0.get(_base(l), l) + (l[len(_base(l)):] if l != _base(l) else "") for l in legs}
for nl in nls:
  for sg in sgs:
   for ws in wss:
    fig, axes = plt.subplots(1, len(bys), figsize=(3.6 * len(bys), 2.6), squeeze=False)
    for ax, by in zip(axes[0], bys):
        for leg in legs:
            for var, ls in (("active", "-"), ("activewait", "--")):
                pts = [(nev, O[(leg, nl, by, nev, sg, ws, var)]) for nev in nevs if (leg, nl, by, nev, sg, ws, var) in O and O[(leg, nl, by, nev, sg, ws, var)]["thr_vs_dormant_med"]]
                if not pts: continue
                ax.plot([p[0] for p in pts], [float(p[1]["thr_vs_dormant_med"]) for p in pts], ls, marker="o", markersize=3,
                        color=COL.get(leg, "k"), label=f"{LAB.get(leg, leg)}{' +wait' if var == 'activewait' else ''}")
        ax.axhline(1.0, color="0.5", linewidth=0.7)
        ax.set_xlabel("posts per CTA per kernel"); ax.set_ylabel("throughput vs dormant (same binary)")
        ax.set_title(f"nlive={nl}, {by} B, {'staggered' if sg else 'synchronized'}, {'warp' if ws else 'thread'} seam", fontsize=8); ax.set_ylim(0, 1.15)
        ax.tick_params(labelsize=7)
    axes[0][0].legend(fontsize=5.5, ncol=2, loc="lower left")
    fig.tight_layout()
    fig.savefig(os.path.join(a.out, f"fig_seam_nlive{nl}_sg{sg}_ws{ws}.pdf")); fig.savefig(os.path.join(a.out, f"fig_seam_nlive{nl}_sg{sg}_ws{ws}.png"), dpi=200)
    plt.close(fig)
print("[seam] figures written")
