#!/usr/bin/env python3
"""Consolidate the resident-cost experiment (run_regcost.sh).

    STAMP=20260901T164505Z python3 analyze_regcost.py

Reads results/regcost/$STAMP/, writes (same dir):
    fig19_regcost.csv   medians over repeats, normalized throughput vs the
                        NET=none sibling -- the resident-cost figure data.
    tab_regcost.tex     per-primitive register/stack deltas by implementation
                        (body lines only, tab:fence idiom).
Prints the headline deltas: mechanism footprint (mgda / inlined), packaging
(RDC ABI floor + stack), P2P-only control, occupancy crossings.
"""
import csv, os, statistics, sys, collections

STAMP = os.environ.get("STAMP")
R = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "results", "regcost")
if not STAMP:
    STAMP = sorted(os.listdir(R))[-1]
D = os.path.join(R, STAMP)
print(f"[analyze_regcost] {D}")

def rows(name):
    p = os.path.join(D, name)
    if not os.path.exists(p):
        return []
    with open(p) as f:
        lines = [l for l in f if l.strip()]
    # leading comment lines (deepep_anchors.csv) precede the header
    while lines and lines[0].startswith("#"):
        lines.pop(0)
    return list(csv.DictReader(lines))

# ---- dynamic matrix: medians over repeats -----------------------------------
runs = collections.defaultdict(list)  # (tag,work,net,nlive,tpb) -> row list
for fn in sorted(os.listdir(D)):
    if not fn.startswith("run_"):
        continue
    for r in rows(fn):
        if r.get("nlive") == "nlive":  # duplicated header (one per rank)
            continue
        k = (r["build"], r["work"], r["net"], int(r["nlive"]), int(r["tpb"]))
        runs[k].append(r)

fig = []
for k, rs in sorted(runs.items()):
    tag, work, net, nlive, tpb = k
    ms = [float(r["ms"]) for r in rs]
    met = [float(r["metric"]) for r in rs]
    ach = max(int(r["blocks_achieved"]) for r in rs)
    fig.append({
        "tag": tag, "work": work, "net": net, "nlive": nlive, "tpb": tpb,
        "regs": int(rs[0]["regs"]), "lmem": int(rs[0]["lmem_bytes"]),
        "blocks_theor": int(rs[0]["blocks_theor"]), "blocks_achieved": ach,
        "ms_med": statistics.median(ms), "ms_min": min(ms), "ms_max": max(ms),
        "metric_med": statistics.median(met),
        "valid_min": min(int(r["valid"]) for r in rs),
    })
for f in fig:  # normalize against the none sibling
    sib = [g for g in fig if g["tag"] == f["tag"] and g["work"] == f["work"]
           and g["nlive"] == f["nlive"] and g["tpb"] == f["tpb"]
           and g["net"] == "none"]
    f["norm"] = (f["metric_med"] / sib[0]["metric_med"]) if sib and \
        sib[0]["metric_med"] > 0 else 0.0

if fig:
    with open(os.path.join(D, "fig19_regcost.csv"), "w") as f:
        w = csv.DictWriter(f, fieldnames=list(fig[0].keys()))
        w.writeheader()
        for r in fig:
            w.writerow(r)
    print(f"  fig19_regcost.csv: {len(fig)} cells "
          f"({sum(1 for r in fig if not r['valid_min'])} invalid)")

# ---- static: headline deltas ------------------------------------------------
static = collections.defaultdict(dict)  # (tag,work,net) -> {nlive: (regs,stack)}
for r in rows("static_resources.csv"):
    if r.get("net") and r.get("nlive"):
        static[(r["tag"], r["work"], r["net"])][int(r["nlive"])] = (
            int(r["regs"]), int(r["stack"]))

print("\n== register delta vs NET=none, W=compute (linked cuobjdump view) ==")
print(f"{'nlive':>6} {'base':>5} | " + " | ".join(
    f"{t:>16}" for t in ("372r", "372i", "372p", "mgda", "gin231")))
nlives = sorted(static.get(("372r", "compute", "none"), {}))
for nl in nlives:
    base = static[("372r", "compute", "none")].get(nl, (0, 0))[0]
    cells = []
    for tag in ("372r", "372i", "372p", "mgda", "gin231"):
        d = static.get((tag, "compute", "dormant"), {}).get(nl)
        b = static.get((tag, "compute", "none"), {}).get(nl)
        cells.append(f"+{d[0]-b[0]:>3} regs {d[1]:>4}B" if d and b else "--")
    print(f"{nl:>6} {base:>5} | " + " | ".join(f"{c:>16}" for c in cells))

# ---- occupancy crossings ----------------------------------------------------
print("\n== occupancy (theoretical blocks/SM) crossings, from attrs ==")
attrs = collections.defaultdict(dict)
for tag in ("372r", "372i", "372p", "mgda", "gin231"):
    for r in rows(f"attrs_{tag}.csv"):
        attrs[(tag, r["work"], r["net"], int(r["tpb"]))][int(r["nlive"])] = (
            int(r["regs"]), int(r["blocks_theor"]))
for tpb in (256, 512):
    for tag in ("372r", "372i", "mgda", "gin231"):
        a_n = attrs.get((tag, "compute", "none", tpb), {})
        a_d = attrs.get((tag, "compute", "dormant", tpb), {})
        diffs = [(nl, a_n[nl][1], a_d[nl][1]) for nl in sorted(a_n)
                 if nl in a_d and a_n[nl][1] != a_d[nl][1]]
        if diffs:
            s = ", ".join(f"nlive={nl}: {b1}->{b2}" for nl, b1, b2 in diffs)
            print(f"  {tag} tpb={tpb}: {s}")
        else:
            print(f"  {tag} tpb={tpb}: no occupancy change at any nlive")

# ---- per-primitive table ----------------------------------------------------
prim = collections.defaultdict(dict)  # tag -> {primitive: (regs, stack-from-static)}
pstack = collections.defaultdict(dict)
for r in rows("static_resources.csv"):
    if not r.get("net") and r["binary"].startswith("regprim"):
        pstack[r["tag"]][r["work"]] = int(r["stack"])
for tag in ("372r", "372i", "372p", "mgda", "dep345", "gin231"):
    for r in rows(f"prim_{tag}.csv"):
        prim[tag][r["primitive"]] = int(r["regs"])

# rows: primitive class -> per-impl (primitive name to look up)
CLASSES = [
    ("put (nbi)", {"mgda": "put", "dep345": "put_warp", "372r": "put",
                   "372i": "put", "372p": "put", "gin231": "put"}),
    ("put + signal", {"372r": "put_signal", "372i": "put_signal",
                      "372p": "put_signal", "gin231": "put_signal",
                      "dep345": "amo_add"}),
    ("signal wait", {"372r": "signal_wait", "372i": "signal_wait",
                     "372p": "signal_wait", "gin231": "signal_wait"}),
    ("QP-local completion", {"mgda": "put_cqe", "dep345": "qp_quiet",
                             "372r": "qp_quiet", "372i": "qp_quiet",
                             "gin231": "flush"}),
    ("PE-wide quiet", {"372r": "pe_quiet", "372i": "pe_quiet",
                       "372p": "pe_quiet"}),
]
COLS = ["mgda", "dep345", "372r", "372i", "372p", "gin231"]
lines = []
for label, m in CLASSES:
    cells = []
    for tag in COLS:
        p = m.get(tag)
        if p and p in prim[tag] and "base" in prim[tag]:
            d = prim[tag][p] - prim[tag]["base"]
            st = pstack[tag].get(p, 0)
            cells.append(f"{d:+d}" + (f" ({st}\\,B)" if st else ""))
        else:
            cells.append("---")
    lines.append(f"{label} & " + " & ".join(cells) + r" \\")
with open(os.path.join(D, "tab_regcost.tex"), "w") as f:
    f.write("% cols: " + " | ".join(COLS) + "\n")
    f.write("% cell: delta regs vs empty-kernel base (stack bytes)\n")
    f.write("\n".join(lines) + "\n")
print(f"\n  tab_regcost.tex written ({len(lines)} primitive rows)")
print("== primitive deltas ==")
print(f"{'primitive':>22} | " + " | ".join(f"{t:>12}" for t in COLS))
for label, ln in zip([c[0] for c in CLASSES], lines):
    print(f"{label:>22} | " + " | ".join(
        f"{c.strip():>12}" for c in
        ln.replace(r" \\", "").split("&")[1:]).replace("\\,B", "B"))

# ---- deepep anchors ---------------------------------------------------------
an = rows("deepep_anchors.csv")
an = [a for a in an if a.get("regs") and not a["object"].startswith("#")]
if an:
    print("\n== DeepEP shipped-kernel anchors (dedup by kernel, max regs) ==")
    best = {}
    for a in an:
        k = a["kernel"]
        if k not in best or int(a["regs"]) > int(best[k]["regs"]):
            best[k] = a
    for k, a in sorted(best.items()):
        print(f"  {a['object']:>16} {k:>10}: {a['regs']} regs, "
              f"{a['stack']}B stack, lmem {a['lmem']}")
