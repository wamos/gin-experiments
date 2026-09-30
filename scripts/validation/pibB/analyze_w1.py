#!/usr/bin/env python3
"""analyze_w1.py <W1-warmstate dir> -- warm-state control summary.
Inputs: e2.csv / minigda_lat.csv / cells.csv / raw.log (run_w1.sh) and cpu_telemetry_<node>.txt (cpu_sampler.sh).
Per cell: the metric (IBRC msgrate M msg/s; mini-proxy putc/rtt p50/p99 us; GDAKI putc p50; mini-gda lat p50 from the
per-iteration rows of the initiator) and the effective frequency of the busiest bench thread on each node during the cell
(GHz = cycles:u / task-clock of threads with >= 0.8 s task-clock per 1 s sample), both over the whole cell and over its
last LAST_S seconds (the timed window sits at the end of every cell). Writes analysis/w1_cells.csv and analysis/w1_summary.csv
(per stack/mode/treatment: median [min, max] over repeats)."""
import csv, collections, os, re, statistics as st, sys
d = sys.argv[1]; LAST_S = 8; INIT = "kolyoz59"; TGT = "kolyoz58"; BUSY_MS = float(os.environ.get("BUSY_MS", 500))
A = os.path.join(d, "analysis"); os.makedirs(A, exist_ok=True)
cells = {r["cell"]: r for r in csv.DictReader(open(os.path.join(d, "cells.csv")))}
tstart = {}
for line in open(os.path.join(d, "raw.log")):
    m = re.match(r"### cell=(\d+) rep=(\d+) t_start=(\d+) ", line)
    if m: tstart[m.group(1)] = int(m.group(3))
# telemetry: {node: [(epoch, tid, comm, cycles, task_ms)]}
tele = collections.defaultdict(list)
for node in (INIT, TGT):
    fn = os.path.join(d, f"cpu_telemetry_{node}.txt")
    if not os.path.exists(fn): continue
    cur = None; acc = {}
    def flush():
        for (tid, comm), v in acc.items():
            if "cycles" in v and "task" in v: tele[node].append((cur, tid, comm, v["cycles"], v["task"]))
    for line in open(fn):
        if line.startswith("PERF "):
            if cur is not None: flush()
            cur = float(line.split()[1]); acc = {}; continue
        p = line.rstrip("\n").split(",")
        if len(p) < 4 or cur is None: continue
        comm, _, tid = p[0].rpartition("-")
        try: val = float(p[1])
        except ValueError: continue
        if p[3].startswith("cycles"): acc.setdefault((tid, comm), {})["cycles"] = val
        elif p[3].startswith("task-clock"): acc.setdefault((tid, comm), {})["task"] = val
    if cur is not None: flush()
def ghz(node, t0, t1):
    s = [(c / (tm / 1e3) / 1e9, tm) for (e, tid, comm, c, tm) in tele.get(node, []) if t0 <= e <= t1 and tm >= BUSY_MS]
    return (round(st.median([x[0] for x in s]), 3), len(s)) if s else ("", 0)
rows = []
def add(cell, stack, cfg, mode, value, unit, p99=""):
    c = cells.get(cell); 
    if not c or c["valid"] != "1": return
    t0 = tstart.get(cell); secs = int(c["secs"])
    base, _, treat = cfg.rpartition("_")
    if base.endswith("_gpu20") : base, treat = base[:-6], "gpu20" + treat  # never happens; treatments have no '_'
    g_all_i = ghz(INIT, t0, t0 + secs) if t0 else ("", 0); g_last_i = ghz(INIT, t0 + secs - LAST_S, t0 + secs) if t0 else ("", 0)
    g_all_t = ghz(TGT, t0, t0 + secs) if t0 else ("", 0); g_last_t = ghz(TGT, t0 + secs - LAST_S, t0 + secs) if t0 else ("", 0)
    rows.append(dict(cell=cell, rep=c["rep"], stack=stack, cfg=base, treat=treat, mode=mode, value=value, unit=unit, p99=p99, secs=secs,
                     ghz_init_cell=g_all_i[0], ghz_init_last=g_last_i[0], n_init=g_all_i[1], ghz_tgt_cell=g_all_t[0], ghz_tgt_last=g_last_t[0], n_tgt=g_all_t[1]))
for line in open(os.path.join(d, "e2.csv")):
    p = line.rstrip("\n").split(",")
    if p[0] == "mode": continue
    try:
        if int(p[13]) != 0: continue
        cell, cfg, stack = p[-1], p[-3], p[-4]
        if p[0].endswith("msgrate"): add(cell, stack, cfg, p[0], float(p[9]), "mmps")
        else: add(cell, stack, cfg, p[0], float(p[11]) / 1e3, "p50_us", float(p[12]) / 1e3)
    except (ValueError, IndexError): continue
mg = os.path.join(d, "minigda_lat.csv")
if os.path.exists(mg):
    per = collections.defaultdict(list)
    with open(mg) as f:
        hdr = f.readline().rstrip("\n").split(","); ix = {k: i for i, k in enumerate(hdr)}
        for line in f:
            p = line.rstrip("\n").split(",")
            if p[ix["host"]] == INIT: per[(p[-1], p[-3], p[ix["mode"]])].append(int(p[ix["dev_ns"]]))
    for (cell, cfg, mode), v in per.items():
        v.sort(); add(cell, "minigda", cfg, mode, v[len(v) // 2] / 1e3, "p50_us", v[min(len(v) - 1, int(0.99 * len(v)))] / 1e3)
keys = ["cell", "rep", "stack", "cfg", "treat", "mode", "value", "unit", "p99", "secs", "ghz_init_cell", "ghz_init_last", "n_init", "ghz_tgt_cell", "ghz_tgt_last", "n_tgt"]
with open(os.path.join(A, "w1_cells.csv"), "w") as f:
    w = csv.DictWriter(f, keys); w.writeheader(); [w.writerow(r) for r in sorted(rows, key=lambda r: int(r["cell"]))]
g = collections.defaultdict(list)
for r in rows: g[(r["stack"], r["cfg"], r["mode"], r["unit"], r["treat"])].append(r)
order = {"cold": 0, "gpu20": 1, "cpu20": 2, "gpu20busy": 3}
with open(os.path.join(A, "w1_summary.csv"), "w") as f:
    w = csv.writer(f); w.writerow(["stack", "cfg", "mode", "unit", "treat", "n", "value_med", "value_min", "value_max", "p99_med", "ghz_init_last_med", "ghz_tgt_last_med", "ghz_init_cell_med"])
    for k in sorted(g, key=lambda k: (k[0], k[1], k[2], order.get(k[4], 9))):
        v = g[k]; vals = [x["value"] for x in v]
        med = lambda f: round(st.median([x[f] for x in v if x[f] != ""]), 3) if any(x[f] != "" for x in v) else ""
        w.writerow([*k, len(v), round(st.median(vals), 3), round(min(vals), 3), round(max(vals), 3), med("p99"), med("ghz_init_last"), med("ghz_tgt_last"), med("ghz_init_cell")])
print(open(os.path.join(A, "w1_summary.csv")).read())
