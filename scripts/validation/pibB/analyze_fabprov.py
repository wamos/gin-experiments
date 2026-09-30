#!/usr/bin/env python3
"""analyze_fabprov.py <stamp dir> -- fabric-lib provenance: the two builds side by side.
Groups e2.csv rows by (cfg without its build tag, mode, bytes, build) and reports the median over
passes for each build plus their difference. a6a78942 = rebuildable from committed source,
11ab460a = the build behind the archived idle/rate/payload rows."""
import csv, collections, os, statistics as st, sys
d = sys.argv[1]
A = os.path.join(d, "analysis"); os.makedirs(A, exist_ok=True)
cells = {r["cell"]: r for r in csv.DictReader(open(os.path.join(d, "cells.csv")))}
vals = collections.defaultdict(list)
for line in open(os.path.join(d, "e2.csv")):
    p = line.rstrip("\n").split(",")
    if p[0] == "mode": continue
    try:
        if int(p[13]) != 0: continue
        cell, cfg = p[-1], p[-3]
        c = cells.get(cell)
        if not c or c["valid"] != "1": continue
        base, _, build = cfg.rpartition("_")
        unit, v = ("mmps", float(p[9])) if p[0].split("_")[-1] in ("msgrate", "rate") else ("p50_us", float(p[11]) / 1e3)
        vals[(base, p[0], int(p[3]), unit, build)].append(v)
    except (ValueError, IndexError): continue
out = [("cfg","mode","bytes","unit","a6a78942","11ab460a","delta","delta_pct","spread_a","spread_b","separated","n_a","n_b")]
keys = sorted({(k[0], k[1], k[2], k[3]) for k in vals}, key=lambda k: (k[1], k[2], k[0]))
worst = (0, None)
for k in keys:
    a = vals.get((*k, "a6a78942"), []); b = vals.get((*k, "11ab460a"), [])
    if not a or not b: continue
    ma, mb = st.median(a), st.median(b)
    pct = 100 * (mb - ma) / ma if ma else 0
    if abs(pct) > abs(worst[0]): worst = (pct, (k, ma, mb))
    sa, sb = max(a) - min(a), max(b) - min(b)
    # "separated" only if the medians differ by more than the larger within-build spread AND the
    # per-pass value ranges of the two builds do not overlap
    sep = abs(mb - ma) > max(sa, sb) and (max(a) < min(b) or max(b) < min(a))
    out.append((k[0], k[1], k[2], k[3], round(ma, 4), round(mb, 4), round(mb - ma, 4), f"{pct:+.2f}",
                round(sa, 4), round(sb, 4), "YES" if sep else "no", len(a), len(b)))
with open(os.path.join(A, "fabprov_summary.csv"), "w", newline="") as f: csv.writer(f).writerows(out)
w = [max(len(str(r[i])) for r in out) for i in range(len(out[0]))]
for i, r in enumerate(out):
    print("  ".join(str(c).ljust(w[j]) for j, c in enumerate(r)))
    if i == 0: print("  ".join("-" * w[j] for j in range(len(w))))
nsep = sum(1 for r in out[1:] if r[10] == "YES")
print(f"\nlargest median gap: {worst[0]:+.2f} % at {worst[1][0] if worst[1] else '-'}")
print(f"cells where the two builds are separated (gap > within-build spread and ranges disjoint): {nsep} of {len(out)-1}")
