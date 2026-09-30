#!/usr/bin/env python3
"""resummarize_sec41.py <sec41 stamp> -- regenerate the BIG-RERUN sec41 medians after the 2026-09-15 makeups.
Writes <stamp>/sec62/summary_minigda_postmakeup.csv, summary_lib_postmakeup.csv and <stamp>/sec62b/summary_sqloc_postmakeup.csv
(the original summaries are kept). mini-gda: per (cell, cfg, mode, rep) p50/p99 of the initiator's per-iteration dev_ns
(nearest rank, sorted[n//2]); median/min/max over reps. Libraries: rank-0 rows (pe column 14), p50_ns/p99_ns columns,
median over reps; the last four fields are rep,pair,stack,cfg (some benches append columns)."""
import csv, gzip, os, statistics as st, sys, collections
S = sys.argv[1]; INIT = sys.argv[2] if len(sys.argv) > 2 else "kolyoz59"
def op(p): return gzip.open(p, "rt") if p.endswith(".gz") else open(p)
def pick(d, name):
    for c in (name, name + ".gz"):
        if os.path.exists(os.path.join(d, c)): return os.path.join(d, c)
def q(v, f): v = sorted(v); return v[min(len(v) - 1, int(f * len(v)))]
def minigda(path, out, key_cols=("cell", "cfg")):
    per = collections.defaultdict(list)
    with op(path) as f:
        hdr = f.readline().rstrip("\n").split(","); ix = {k: i for i, k in enumerate(hdr)}
        for line in f:
            p = line.rstrip("\n").split(",")
            # the swap_* cells run the reverse direction: their initiator is the other node
            init = ("kolyoz58" if INIT == "kolyoz59" else "kolyoz59") if p[ix["cfg"]].startswith("swap") else INIT
            if p[ix["host"]] != init: continue
            per[(p[ix["cell"]], p[ix["cfg"]], p[ix["mode"]], int(p[ix["rep"]]))].append(int(p[ix["dev_ns"]]))
    agg = collections.defaultdict(list)
    for (c, cfg, m, r), v in per.items(): agg[(c, cfg, m)].append((r, q(v, 0.5) / 1e3, q(v, 0.99) / 1e3, len(v)))
    with open(out, "w") as f:
        w = csv.writer(f); w.writerow(["cell", "cfg", "mode", "reps", "p50_us_med", "p50_us_min", "p50_us_max", "p99_us_med", "per_rep_p50", "samples_per_rep"])
        for k in sorted(agg):
            v = sorted(agg[k]); p50 = [x[1] for x in v]
            w.writerow([*k, len(v), round(st.median(p50), 3), round(min(p50), 3), round(max(p50), 3), round(st.median([x[2] for x in v]), 3),
                        ";".join(f"r{x[0]}={x[1]:.3f}" for x in v), ";".join(str(x[3]) for x in v)])
    return agg
def lib(path, out):
    agg = collections.defaultdict(list)
    with op(path) as f:
        f.readline()
        for line in f:
            p = line.rstrip("\n").split(",")
            try:
                if int(p[13]) != 0: continue
                agg[(p[-2], p[-1], p[0])].append((int(p[-4]), float(p[11]) / 1e3, float(p[12]) / 1e3))
            except (ValueError, IndexError): continue
    with open(out, "w") as f:
        w = csv.writer(f); w.writerow(["stack", "cfg", "mode", "n", "p50_us_med", "p50_us_min", "p50_us_max", "p99_us_med", "per_rep_p50"])
        for k in sorted(agg):
            v = sorted(agg[k]); p50 = [x[1] for x in v]
            w.writerow([*k, len(v), round(st.median(p50), 3), round(min(p50), 3), round(max(p50), 3), round(st.median([x[2] for x in v]), 3), ";".join(f"r{x[0]}={x[1]:.3f}" for x in v)])
    return agg
a = minigda(pick(os.path.join(S, "sec62"), "minigda_lat.csv"), os.path.join(S, "sec62", "summary_minigda_postmakeup.csv"))
b = lib(pick(os.path.join(S, "sec62"), "lib.csv"), os.path.join(S, "sec62", "summary_lib_postmakeup.csv"))
c = minigda(pick(os.path.join(S, "sec62b"), "minigda_lat.csv"), os.path.join(S, "sec62b", "summary_sqloc_postmakeup.csv"))
for k in [("o5p2d", "rtt", "rtt"), ("o1p1", "inline8", "lat"), ("o5p2d", "inline8", "lat"), ("o5p2d", "inline8", "issue")]:
    print("minigda", k, sorted(a.get(k, [])))
for k in [("ibgda", "rc2_rtt", "rtt"), ("ibgda", "rc16_rtt", "rtt")]:
    print("lib", k, sorted(b.get(k, [])))
for k in sorted(c):
    if k[0] in ("o2p1", "o5p2"): print("sqloc", k, [round(x[1], 3) for x in sorted(c[k])])
