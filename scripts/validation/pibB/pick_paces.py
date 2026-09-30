#!/usr/bin/env python3
"""pick_paces.py <H3-load dir> [levels] -- from the h3pilot cells (bg-pace-ns sweep at 64 background CTAs), pick
index-matched pace values for GDAKI and mini-proxy whose achieved background rates (bg_win_mmps of the initiator,
the rate carried during the probe window) are as close as possible, within the range both stacks can sustain.
Prints the H3_PACE_GDAKI / H3_PACE_MPROXY lists and the expected rates."""
import csv, os, sys, collections
d = sys.argv[1]; nlev = int(sys.argv[2]) if len(sys.argv) > 2 else 3
rows = collections.defaultdict(dict)          # stack -> pace -> (rate, p50)
for line in open(os.path.join(d, "summary_e2.csv")):
    p = line.rstrip("\n").split(",")
    if p[0] != "h3pilot": continue
    stack, cfg = p[1], p[2]
    pace = int(cfg.rsplit("_p", 1)[1])
    rows[stack][pace] = (float(p[12]), float(p[7]))      # bg_win_mmps_med, p50_us_med
for s in rows: print(s, sorted((k, round(v[0], 2), round(v[1], 2)) for k, v in rows[s].items()))
if len(rows) < 2: sys.exit("need both stacks in the pilot")
g, m = rows["gdaki"], rows["mproxy"]
lo = max(min(v[0] for v in g.values()), min(v[0] for v in m.values()))
hi = min(max(v[0] for v in g.values()), max(v[0] for v in m.values()))
targets = [lo + (hi - lo) * i / (nlev - 1) for i in range(nlev)] if nlev > 1 else [hi]
pg, pm, exp = [], [], []
for t in targets:
    kg = min(g, key=lambda k: abs(g[k][0] - t)); km = min(m, key=lambda k: abs(m[k][0] - t))
    pg.append(kg); pm.append(km); exp.append((round(t, 2), round(g[kg][0], 2), round(m[km][0], 2)))
print("common sustainable range (M msg/s): %.2f .. %.2f" % (lo, hi))
print("targets / gdaki achieved / mproxy achieved:", exp)
print('H3_PACE_GDAKI="%s" H3_PACE_MPROXY="%s"' % (" ".join(map(str, pg)), " ".join(map(str, pm))))
