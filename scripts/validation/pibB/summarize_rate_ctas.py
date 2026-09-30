#!/usr/bin/env python3
"""summarize_rate_ctas.py <rate_ctas stamp dir> -- per (stack, cfg) medians over repeats of the rank-0 msgrate rows.
lib_rate.csv rows carry 24 base columns, optionally 5 SEC43 columns, then rep,pair,stack,cfg: parse positionally from
the end. Writes <stamp>/summary_rate_ctas.csv and prints it."""
import csv, os, statistics as st, sys, collections
d = sys.argv[1]; rows = collections.defaultdict(list)
with open(os.path.join(d, "lib_rate.csv")) as f:
    for line in f:
        p = line.rstrip("\n").split(",")
        if not p[0].endswith("msgrate"): continue
        if int(p[13]) != 0: continue
        rep, pair, stack, cfg = p[-4], p[-3], p[-2], p[-1]
        rows[(stack, cfg)].append((int(rep), float(p[9]), int(p[4]), int(p[5]), float(p[14])))
out = os.path.join(d, "summary_rate_ctas.csv")
with open(out, "w") as f:
    w = csv.writer(f); w.writerow(["stack", "cfg", "ctas", "threads", "reps", "mmps_median", "mmps_min", "mmps_max", "per_rep", "sm_mhz_min"])
    for (stack, cfg), v in sorted(rows.items(), key=lambda kv: (kv[0][0], kv[1][0][2], kv[0][1])):
        m = [x[1] for x in sorted(v)]
        w.writerow([stack, cfg, v[0][2], v[0][3], len(v), f"{st.median(m):.2f}", f"{min(m):.2f}", f"{max(m):.2f}", ";".join(f"{x:.2f}" for x in m), min(x[4] for x in v)])
print(open(out).read())
