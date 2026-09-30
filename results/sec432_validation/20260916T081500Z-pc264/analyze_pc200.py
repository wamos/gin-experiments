#!/usr/bin/env python3
"""Summarise the pc200 producer/consumer cells: validity (dependent output hash equals the
single-GPU loopback reference) and the cost of the dependency (dep=1 vs dep=0, same traffic)."""
import csv, glob, os, statistics as st
D = os.path.dirname(os.path.abspath(__file__))
rows = []
for f in sorted(glob.glob(os.path.join(D, "raw", "pc200_*.csv"))):
    if ".stall" in f: continue
    with open(f) as fh:
        for r in csv.DictReader(fh):
            if r.get("pc") != "pc": continue
            r["_file"] = os.path.basename(f); rows.append(r)
key = lambda r: (r["impl"], r["build"], int(r["nev"]), int(r["dep"]), int(r["rank"]))
cells = {}
for r in rows: cells.setdefault(key(r), []).append(r)
print(f"rows={len(rows)} cells={len(cells)} passes={sorted(set(r['pass'] for r in rows))}")
bad = [r for r in rows if r["hash_match"] != "1"]
print(f"hash_match failures: {len(bad)}")
out = [("impl","build","nev","rank","passes","ms_dep1","ms_dep0","delta_us","delta_pct","hash_match","exp_msgs")]
for (impl, build, nev, rank) in sorted({(k[0],k[1],k[2],k[4]) for k in cells}):
    d1 = cells.get((impl,build,nev,1,rank), []); d0 = cells.get((impl,build,nev,0,rank), [])
    if not d1 or not d0: continue
    m1 = st.median([float(r["ms_med"]) for r in d1]); m0 = st.median([float(r["ms_med"]) for r in d0])
    hm = all(r["hash_match"] == "1" for r in d1 + d0)
    out.append((impl, build, nev, rank, len(d1), f"{m1:.4f}", f"{m0:.4f}",
                f"{(m1-m0)*1000:+.1f}", f"{100*(m1-m0)/m0:+.2f}", "yes" if hm else "NO",
                d1[0]["exp_msgs"]))
w = [max(len(str(r[i])) for r in out) for i in range(len(out[0]))]
for i, r in enumerate(out):
    print("  ".join(str(c).ljust(w[j]) for j, c in enumerate(r)))
    if i == 0: print("  ".join("-"*w[j] for j in range(len(w))))
with open(os.path.join(D, "summary_pc200.csv"), "w", newline="") as fh:
    csv.writer(fh).writerows(out)
# distinct hashes between dep=1 and dep=0 prove the dependency is real
for (impl, build, nev, rank) in sorted({(k[0],k[1],k[2],k[4]) for k in cells}):
    h1 = {r["hash"] for r in cells.get((impl,build,nev,1,rank), [])}
    h0 = {r["hash"] for r in cells.get((impl,build,nev,0,rank), [])}
    if h1 and h0 and (h1 & h0):
        print(f"WARNING dep=1 and dep=0 share a hash: {impl} {build} nev={nev} rank={rank}")
