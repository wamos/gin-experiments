#!/usr/bin/env python3
"""summarize_e2.py <run_sec43-style stamp dir> [--legs h3,h3pilot] -- per (leg, stack, cfg, mode, bytes, bg) medians over
repeats of the valid rows in e2.csv (rows whose cell is valid in cells.csv). Rows carry 24 base columns, 5 SEC43 columns,
then rep,pair,stack,cfg,leg,cell. Rank-0 rows only (pe column 14). Latency in us, rates in M msg/s.
Writes <stamp>/summary_e2.csv and prints it. Also joins each cell's t_start (raw.log) and secs for telemetry mapping
into <stamp>/cells_timing.csv."""
import csv, os, re, statistics as st, sys, collections
d = sys.argv[1]; legs = set(sys.argv[3].split(",")) if len(sys.argv) > 3 and sys.argv[2] == "--legs" else None
cells = {r["cell"]: r for r in csv.DictReader(open(os.path.join(d, "cells.csv")))}
grp = collections.defaultdict(list)
for line in open(os.path.join(d, "e2.csv")):
    p = line.rstrip("\n").split(",")
    if p[0] == "mode": continue
    try:
        cell, leg, cfg, stack, pair, rep = p[-1], p[-2], p[-3], p[-4], p[-5], int(p[-6])
        if int(p[13]) != 0 or cells.get(cell, {}).get("valid") != "1": continue
        if legs and leg not in legs: continue
        grp[(leg, stack, cfg, p[0], int(p[3]), int(p[22]))].append(dict(rep=rep, cell=cell, mmps=float(p[9]), gbps=float(p[10]),
            p50=float(p[11]) / 1e3, p99=float(p[12]) / 1e3, bg=float(p[23]), bgwin=float(p[24]), bgpeer=float(p[25]),
            ppq=p[26], queues=p[27], sm=float(p[14])))
    except (ValueError, IndexError):
        continue
out = os.path.join(d, "summary_e2.csv")
with open(out, "w") as f:
    w = csv.writer(f)
    w.writerow(["leg", "stack", "cfg", "mode", "bytes", "bg", "n", "p50_us_med", "p50_us_min", "p50_us_max", "p99_us_med",
                "bg_mmps_med", "bg_win_mmps_med", "bg_peer_win_mmps_med", "mmps_med", "gbps_med", "producers_per_queue", "queues", "per_rep_p50", "cells"])
    for k in sorted(grp, key=lambda k: (k[0], k[1], k[2], k[4], k[5])):
        v = sorted(grp[k], key=lambda x: x["rep"]); m = lambda f: round(st.median([x[f] for x in v]), 4)
        w.writerow([*k, len(v), m("p50"), round(min(x["p50"] for x in v), 3), round(max(x["p50"] for x in v), 3), m("p99"),
                    m("bg"), m("bgwin"), m("bgpeer"), m("mmps"), m("gbps"), v[0]["ppq"], v[0]["queues"],
                    ";".join(f"r{x['rep']}={x['p50']:.3f}" for x in v), ";".join(x["cell"] for x in v)])
ts = {}
if os.path.exists(os.path.join(d, "raw.log")):
    for line in open(os.path.join(d, "raw.log")):
        m = re.match(r"### cell=(\d+) rep=(\d+) t_start=(\d+) (\S+) ", line)
        if m: ts[m.group(1)] = (int(m.group(3)), m.group(4))
with open(os.path.join(d, "cells_timing.csv"), "w") as f:
    w = csv.writer(f); w.writerow(["cell", "rep", "tag", "t_start", "secs", "valid", "flags"])
    for c, r in cells.items():
        if c in ts: w.writerow([c, r["rep"], ts[c][1], ts[c][0], r["secs"], r["valid"], r["flags"]])
print(open(out).read())
