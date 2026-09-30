#!/usr/bin/env python3
"""analyze_r3_ibrc.py <cold-stamp-dir> [warm-summary.csv] -- pair the cold IBRC payload sweep with
the warm one (results/bigrerun/first_20260914T220735Z/summary_medians.csv by default).

Per (stack, cfg, mode, bytes): median [min, max] over the cold repeats, the warm median, the
difference, and the effective frequency of the busiest bench thread on each node during the cell
(GHz = cycles:u / task-clock, threads with >= BUSY_MS of task-clock per sample; the timed window
sits at the end of a cell, so the last LAST_S seconds are reported separately).
Writes analysis/r3_cells.csv and analysis/r3_summary.csv."""
import csv, collections, os, re, statistics as st, sys
d = sys.argv[1]
ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))
warm_fn = sys.argv[2] if len(sys.argv) > 2 else os.path.join(ROOT, "results/bigrerun/first_20260914T220735Z/summary_medians.csv")
LAST_S = 8; INIT = "kolyoz59"; TGT = "kolyoz58"; BUSY_MS = float(os.environ.get("BUSY_MS", 500))
A = os.path.join(d, "analysis"); os.makedirs(A, exist_ok=True)
cells = {r["cell"]: r for r in csv.DictReader(open(os.path.join(d, "cells.csv")))}
tstart = {}
for line in open(os.path.join(d, "raw.log")):
    m = re.match(r"### cell=(\d+) rep=(\d+) t_start=(\d+) ", line)
    if m: tstart[m.group(1)] = int(m.group(3))
if not tstart:
    # run_bigrerun_first.sh's raw.log has no t_start= field (it was added in run_w1.sh). Fall back to
    # the driver log's per-cell progress lines: "== c<cell> r<rep> ... HH:MM:SS" (UTC, stamp's date).
    import datetime, glob
    stamp = os.path.basename(os.path.normpath(d))
    day = datetime.datetime.strptime(stamp[:8], "%Y%m%d").replace(tzinfo=datetime.timezone.utc)
    logs = sorted(glob.glob(os.path.join(os.path.dirname(os.path.normpath(d)), f"*{stamp}*.log")))
    prev = None
    for fn in logs:
        for line in open(fn, errors="ignore"):
            m = re.match(r"== c(\d+) r\d+ .* (\d\d):(\d\d):(\d\d)\s*$", line)
            if not m: continue
            t = day + datetime.timedelta(hours=int(m.group(2)), minutes=int(m.group(3)), seconds=int(m.group(4)))
            if prev is not None and t < prev: t += datetime.timedelta(days=1)   # campaign crossed midnight
            prev = t
            tstart[m.group(1)] = int(t.timestamp())
tele = collections.defaultdict(list)
for node in (INIT, TGT):
    fn = os.path.join(d, f"cpu_telemetry_{node}.txt")
    if not os.path.exists(fn): continue
    cur = None; acc = {}
    def flush(cur=lambda: cur):  # bound below
        pass
    cur = None; acc = {}
    lines = open(fn).read().splitlines()
    def emit(cur, acc):
        for (tid, comm), v in acc.items():
            if "cycles" in v and "task" in v: tele[node].append((cur, tid, comm, v["cycles"], v["task"]))
    for line in lines:
        if line.startswith("PERF "):
            if cur is not None: emit(cur, acc)
            cur = float(line.split()[1]); acc = {}; continue
        p = line.split(",")
        if len(p) < 4 or cur is None: continue
        comm, _, tid = p[0].rpartition("-")
        try: val = float(p[1])
        except ValueError: continue
        if p[3].startswith("cycles"): acc.setdefault((tid, comm), {})["cycles"] = val
        elif p[3].startswith("task-clock"): acc.setdefault((tid, comm), {})["task"] = val
    if cur is not None: emit(cur, acc)
def ghz(node, t0, t1):
    s = [c / (tm / 1e3) / 1e9 for (e, tid, comm, c, tm) in tele.get(node, []) if t0 <= e <= t1 and tm >= BUSY_MS]
    return round(st.median(s), 3) if s else ""
rows = []
for line in open(os.path.join(d, "e2.csv")):
    p = line.rstrip("\n").split(",")
    if p[0] == "mode": continue
    try:
        if int(p[13]) != 0: continue                      # initiator rows only
        cell, cfg, stack, rep = p[-1], p[-3], p[-4], p[-6]
        c = cells.get(cell)
        if not c or c["valid"] != "1": continue
        t0 = tstart.get(cell); secs = int(c["secs"])
        unit, value = ("mmps", float(p[9])) if p[0].endswith("msgrate") else ("p50_us", float(p[11]) / 1e3)
        rows.append(dict(cell=cell, rep=rep, stack=stack, cfg=cfg, mode=p[0], bytes=int(p[3]), unit=unit,
                         value=value, p99_us=float(p[12]) / 1e3, gbps=float(p[10]), secs=secs,
                         ghz_init_last=ghz(INIT, t0 + secs - LAST_S, t0 + secs) if t0 else "",
                         ghz_init_cell=ghz(INIT, t0, t0 + secs) if t0 else "",
                         ghz_tgt_last=ghz(TGT, t0 + secs - LAST_S, t0 + secs) if t0 else ""))
    except (ValueError, IndexError): continue
keys = ["cell","rep","stack","cfg","mode","bytes","unit","value","p99_us","gbps","secs","ghz_init_last","ghz_init_cell","ghz_tgt_last"]
with open(os.path.join(A, "r3_cells.csv"), "w", newline="") as f:
    w = csv.DictWriter(f, keys); w.writeheader()
    [w.writerow(r) for r in sorted(rows, key=lambda r: int(r["cell"]))]
warm = {}
if os.path.exists(warm_fn):
    for r in csv.DictReader(open(warm_fn)):
        if r.get("bg_ctas") not in ("0", "", None): continue
        k = (r["stack"], r["cfg"], r["mode"], int(r["bytes"]))
        warm[k] = r
g = collections.defaultdict(list)
for r in rows: g[(r["stack"], r["cfg"], r["mode"], r["bytes"], r["unit"])].append(r)
out = [("stack","cfg","mode","bytes","unit","n","cold_med","cold_min","cold_max","cold_p99","warm_med","delta","delta_pct","ghz_last_med","ghz_cell_med")]
for k in sorted(g, key=lambda k: (k[0], k[2], k[3])):
    v = g[k]; vals = [x["value"] for x in v]
    wr = warm.get((k[0], k[1], k[2], k[3]))
    wm = float(wr["mmps_med"] if k[4] == "mmps" else wr["p50_us_med"]) if wr else ""
    med = lambda f: round(st.median([x[f] for x in v if x[f] != ""]), 3) if any(x[f] != "" for x in v) else ""
    cm = round(st.median(vals), 4)
    out.append((k[0], k[1], k[2], k[3], k[4], len(v), cm, round(min(vals), 4), round(max(vals), 4),
                med("p99_us"), wm, round(wm - cm, 4) if wm != "" else "",
                (f"{100*(wm-cm)/cm:+.1f}" if wm != "" and cm else ""), med("ghz_init_last"), med("ghz_init_cell")))
with open(os.path.join(A, "r3_summary.csv"), "w", newline="") as f: csv.writer(f).writerows(out)
w = [max(len(str(r[i])) for r in out) for i in range(len(out[0]))]
for i, r in enumerate(out):
    print("  ".join(str(c).ljust(w[j]) for j, c in enumerate(r)))
    if i == 0: print("  ".join("-" * w[j] for j in range(len(w))))
