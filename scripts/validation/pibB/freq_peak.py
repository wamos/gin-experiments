#!/usr/bin/env python3
"""freq_peak.py <stamp dir> -- per-cell worker-core frequency, reported as the BUSIEST 1 s sample
rather than the median over the cell. Short cells (a cold latency cell runs 7-9 s in total) spend
most of their wall time in MPI/NVSHMEM/CUDA initialisation, where the sampled thread is mostly in
kernel mode; the median over such a cell understates the frequency during the timed loop, while the
maximum picks the sample that actually overlaps it. GHz = cycles:u / task-clock of one thread in one
1 s sample, threads with >= BUSY_MS of task-clock only."""
import csv, collections, os, re, statistics as st, sys
d = sys.argv[1]; INIT = "kolyoz59"; TGT = "kolyoz58"; BUSY_MS = float(os.environ.get("BUSY_MS", 300))
cells = {r["cell"]: r for r in csv.DictReader(open(os.path.join(d, "cells.csv")))}
tstart = {}
for line in open(os.path.join(d, "raw.log")):
    m = re.match(r"### cell=(\d+) rep=(\d+) t_start=(\d+) ", line)
    if m: tstart[m.group(1)] = int(m.group(3))
tele = collections.defaultdict(list)
for node in (INIT, TGT):
    fn = os.path.join(d, f"cpu_telemetry_{node}.txt")
    if not os.path.exists(fn): continue
    cur = None; acc = {}
    def emit(cur, acc):
        for (tid, comm), v in acc.items():
            if "cycles" in v and "task" in v and v["task"] >= BUSY_MS:
                tele[node].append((cur, comm, v["cycles"] / (v["task"] / 1e3) / 1e9, v["task"]))
    for line in open(fn):
        if line.startswith("PERF "):
            if cur is not None: emit(cur, acc)
            cur = float(line.split()[1]); acc = {}; continue
        p = line.rstrip("\n").split(",")
        if len(p) < 4 or cur is None: continue
        comm, _, tid = p[0].rpartition("-")
        try: val = float(p[1])
        except ValueError: continue
        if p[3].startswith("cycles"): acc.setdefault((tid, comm), {})["cycles"] = val
        elif p[3].startswith("task-clock"): acc.setdefault((tid, comm), {})["task"] = val
    if cur is not None: emit(cur, acc)
def peak(node, t0, t1):
    s = [(g, comm) for (e, comm, g, tm) in tele.get(node, []) if t0 <= e <= t1]
    return (round(max(s)[0], 2), max(s)[1], len(s)) if s else ("", "", 0)
rows = collections.defaultdict(list)
for cell, c in cells.items():
    if c["valid"] != "1" or cell not in tstart: continue
    t0 = tstart[cell]; t1 = t0 + int(c["secs"])
    base, _, treat = c["cfg"].rpartition("_")
    p = peak(INIT, t0, t1)
    if p[0] != "": rows[(c["stack"], base, c["mode"], treat)].append(p)
print(f"{'stack':9} {'cfg':16} {'mode':13} {'treat':6} {'n':>2} {'peak_GHz_med':>12} {'range':>13}  busiest thread")
for k in sorted(rows):
    v = [x[0] for x in rows[k]]
    comms = collections.Counter(x[1] for x in rows[k]).most_common(1)[0][0]
    print(f"{k[0]:9} {k[1]:16} {k[2]:13} {k[3]:6} {len(v):>2} {st.median(v):>12.2f} {min(v):>6.2f}-{max(v):<6.2f}  {comms}")
