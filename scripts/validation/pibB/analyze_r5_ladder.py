#!/usr/bin/env python3
"""analyze_r5_ladder.py <stamp dir> [canonical dir] -- the randomized-order ladder placement rerun.
Per block/cfg: median M msg/s over the passes with [min-max], the in-kernel SM clock and its spread
(clock locking is denied on kolyoz, so the clock is reported rather than fixed), the actual SM
placement measured by the probe next to each cell, and the canonical stamp's value for the same
cell. Blocks are never pooled: B5 (64 QPs over C CTAs) and C5 (32 QPs per CTA) stay separate."""
import csv, collections, os, statistics as st, sys
d = sys.argv[1]
ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))
canon = sys.argv[2] if len(sys.argv) > 2 else os.path.join(ROOT, "results/ladder/20260911T185327Z/minigda_rate.csv")
A = os.path.join(d, "analysis"); os.makedirs(A, exist_ok=True)
def load(fn):
    rows = []
    with open(fn) as f:
        hdr = f.readline().rstrip("\n").split(",")
        ix = {k: i for i, k in enumerate(hdr)}
        for line in f:
            p = line.rstrip("\n").split(",")
            if len(p) < len(hdr): continue
            rows.append((p, ix))
    return rows
cur = load(os.path.join(d, "minigda_rate.csv"))
vals, clk = collections.defaultdict(list), collections.defaultdict(list)
for p, ix in cur:
    if p[ix["host"]] != "kolyoz59": continue
    k = (p[ix["cell"]], p[ix["cfg"]])          # 'cell' column holds the block tag (B5/C5/B2)
    vals[k].append(float(p[ix["mops"]])); clk[k].append(float(p[ix["sm_mhz"]]))
ref = collections.defaultdict(list)
if os.path.exists(canon):
    for p, ix in load(canon):
        if p[ix["host"]] != "kolyoz59": continue
        ref[(p[ix["cell"]], p[ix["cfg"]])].append(float(p[ix["mops"]]))
sm = collections.defaultdict(set); smn = collections.defaultdict(set)
for r in csv.DictReader(open(os.path.join(d, "smid.csv"))):
    sm[(r["block"], r["cfg"])].add(int(r["distinct_sms"]))
    smn[(r["block"], r["cfg"])].update(r["smids"].split(";"))
out = [("block","cfg","n","mops_med","mops_min","mops_max","spread_pct","sm_mhz_med","sm_mhz_spread",
        "ctas_expected","distinct_sms","distinct_sms_seen_total","canonical_med","n_canon","delta_pct")]
def ctas_of(cfg):
    for part in cfg.split("_"):
        if part.startswith("c") and part[1:].isdigit(): return int(part[1:])
    return 16 if cfg.startswith("cta_q16") else 1
for k in sorted(vals, key=lambda k: (k[0], ctas_of(k[1]), k[1])):
    v = vals[k]; c = clk[k]; rv = ref.get(k, [])
    med = st.median(v); rmed = st.median(rv) if rv else ""
    out.append((k[0], k[1], len(v), round(med, 2), round(min(v), 2), round(max(v), 2),
                round(100 * (max(v) - min(v)) / med, 1) if med else "",
                round(st.median(c), 0), round(max(c) - min(c), 0), ctas_of(k[1]),
                ";".join(str(x) for x in sorted(sm.get(k, []))), len(smn.get(k, [])),
                round(rmed, 2) if rv else "", len(rv),
                f"{100 * (med - rmed) / rmed:+.1f}" if rv else ""))
with open(os.path.join(A, "r5_ladder_summary.csv"), "w", newline="") as f: csv.writer(f).writerows(out)
w = [max(len(str(r[i])) for r in out) for i in range(len(out[0]))]
for i, r in enumerate(out):
    print("  ".join(str(c).ljust(w[j]) for j, c in enumerate(r)))
    if i == 0: print("  ".join("-" * w[j] for j in range(len(w))))
