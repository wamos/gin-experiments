#!/usr/bin/env python3
"""report_rt.py --stamp <dir> [--out RESULTS.md]

Tables-only results summary from the analyzer outputs in <dir>:
validation.csv, kernel_times.csv, summary.csv, instrumentation_overhead.csv, operations.csv, intervals.csv.
Every number keeps its definition: CUDA-event intervals (caller stream, see ll_runtime.py), kineto kernel durations
(separate profiled launches), marker intervals and per-call records (instrumented builds only, elapsed time on one
GPU clock, including stalls and scheduling; never summed across warps into a share of kernel time).
"""
import argparse
import csv
import os

import numpy as np
import pandas as pd

ap = argparse.ArgumentParser()
ap.add_argument("--stamp", required=True)
ap.add_argument("--out", default=None)
args = ap.parse_args()
D = args.stamp
OUT = args.out or os.path.join(D, "RESULTS.md")
lines = []


def md(df, floatfmt="{:.1f}"):
    if df is None or df.empty:
        return "_(no rows)_\n"
    cols = list(df.columns)
    out = ["| " + " | ".join(map(str, cols)) + " |", "|" + "---|" * len(cols)]
    for _, r in df.iterrows():
        cells = []
        for c in cols:
            x = r[c]
            if isinstance(x, (float, np.floating)):
                cells.append("" if np.isnan(x) else floatfmt.format(x))
            else:
                cells.append(str(x))
        out.append("| " + " | ".join(cells) + " |")
    return "\n".join(out) + "\n"


def rd(name):
    p = os.path.join(D, name)
    if not os.path.exists(p):
        return pd.DataFrame()
    if name == "validation.csv":  # pandas C parser segfaults on this file in the analysis venv
        return pd.DataFrame(list(csv.DictReader(open(p, newline=""))))
    return pd.read_csv(p)


val, kt, sm, ov, ops, iv = (rd(n) for n in ("validation.csv", "kernel_times.csv", "summary.csv",
                                           "instrumentation_overhead.csv", "operations.csv", "intervals.csv"))
lines.append(f"# DeepEP LL runtime results — `{os.path.basename(os.path.normpath(D))}`\n")
lines.append("Units µs unless stated. Event = CUDA-event interval on the caller stream around the host call "
             "(includes the comm-stream kernel and DeepEP stream handoffs). Kernel = kineto GPU-kernel duration from "
             "separate profiled launches. Repeat = one launch process (the independent unit); per-repeat value = median "
             "over its timed iterations; reported = median [min, max] over repeats. `max` rank = per-iteration maximum "
             "rank duration (straggler metric, not a cross-GPU span).\n")

# ---------------- validation ----------------
if not val.empty:
    val["valid_b"] = val["valid"].astype(str) == "True"
    g = val.groupby(["pair", "variant", "transport", "tokens"]).agg(runs=("rep", "nunique"), rank_runs=("rank", "size"),
                                                           valid=("valid_b", "sum")).reset_index()
    lines.append("## Validation\n")
    lines.append(md(g))
    badv = val[~val["valid_b"]]
    if len(badv):
        lines.append("Invalid rank-runs (excluded from all tables):\n")
        lines.append(md(badv[["pair", "variant", "transport", "tokens", "rep", "rank", "host", "errors"]]))

# ---------------- intact runtime ----------------
if not sm.empty:
    lines.append("## Intact runtime (per rank, median [min, max] over repeats)\n")
    rows = []
    for _, r in sm.iterrows():
        def f(col):
            m = r.get(f"{col}_rep_median")
            if m is None or (isinstance(m, float) and np.isnan(m)):
                return ""
            return f"{m:.1f} [{r[f'{col}_rep_min']:.1f}, {r[f'{col}_rep_max']:.1f}]"
        rows.append(dict(pair=r["pair"], variant=r["variant"], mode=r["mode"], transport=r["transport"], tokens=r["tokens"], rank=r["rank"],
                         host=r.get("host", ""), repeats=r["repeats"], event_dispatch=f("event_dispatch_median"),
                         event_combine=f("event_combine_median"), event_total=f("event_total_median"),
                         event_total_p95=f("event_total_p95"), kernel_dispatch=f("kernel_dispatch_median"),
                         kernel_combine=f("kernel_combine_median")))
    t = pd.DataFrame(rows)
    for (pr, tr, tok), g in t[t["mode"].isin(["A", "B"])].groupby(["pair", "transport", "tokens"]):
        lines.append(f"### {pr} (first node = rank 0), {tr}, {tok} tokens — production (A) and disabled instrumentation (B)\n")
        lines.append(md(g.drop(columns=["pair", "transport", "tokens"])))
    # node-level view: median over ranks of each node per repeat
    num = kt[kt["rank"].astype(str) != "max"].copy()
    if not num.empty:
        num["node_rank0"] = num["rank"].astype(int) // 4
        nd = (num.groupby(["pair", "variant", "mode", "transport", "tokens", "host", "rep"])[["event_dispatch_median", "event_combine_median",
                                                                                   "kernel_dispatch_median", "kernel_combine_median"]]
              .median().groupby(["pair", "variant", "mode", "transport", "tokens", "host"]).agg(["median", "min", "max"]))
        nd.columns = [f"{a}_{b}" for a, b in nd.columns]
        lines.append("### Per node (median over the node's 4 ranks per repeat; then median/min/max over repeats)\n")
        lines.append(md(nd.reset_index()[nd.reset_index()["mode"].isin(["A", "B"])]))

# ---------------- perturbation ----------------
if not ov.empty:
    lines.append("## Instrumentation effect (ratio other/base; per repeat = median over ranks; budget 2% median, 5% p95)\n")
    keep = ov[ov["metric"].isin(["event_total_median", "event_total_p95", "kernel_dispatch_median", "kernel_combine_median",
                                 "kernel_dispatch_p95", "kernel_combine_p95"])]
    lines.append(md(keep[["pair", "transport", "tokens", "base", "variant_mode", "metric", "repeats", "ratio_rep_median", "ratio_rep_min",
                          "ratio_rep_max", "worst_rank_ratio_max", "within_budget"]], floatfmt="{:.4f}"))

# ---------------- census ----------------
if not ops.empty:
    lines.append("## Executed operations per launch (census, instrumented build, mode F)\n")
    cen = ops[ops["source"] == "census_records"]
    if not cen.empty:
        g = cen.groupby(["pair", "transport", "tokens", "op", "kind"]).agg(
            rank_runs=("rank", lambda s: len(set(zip(cen.loc[s.index, "rep"], s)))),
            transfers_per_rank=("per_launch_transfers", "sum"), wqes=("per_launch_wqes", "sum"),
            posted=("per_launch_posted", "sum"), doorbells=("per_launch_doorbells", "sum"), bytes=("per_launch_bytes", "sum")).reset_index()
        for c in ("transfers_per_rank", "wqes", "posted", "doorbells", "bytes"):
            g[c] = g[c] / g["rank_runs"]
        lines.append("Means over (repeat, rank) of the per-launch sums over destinations.\n")
        lines.append(md(g))
        key = ["pair", "transport", "tokens", "rep", "rank", "op", "kind", "dst"]
        e = ops[ops["source"].str.startswith("expected")].set_index(key)["per_launch_transfers"]
        c = cen.set_index(key)["per_launch_transfers"]
        j = pd.concat([c.rename("census"), e.rename("expected")], axis=1).fillna(0)
        lines.append(f"Census vs route/layout expectation: {len(j)} rows, {(j['census'] != j['expected']).sum()} mismatches.\n")
    q = ops[ops["source"] == "device_qp_census"]
    if not q.empty:
        lines.append(f"Device QP index deltas: {len(q)} rows; resv_head == prod_idx on {(q['resv_head_delta'] == q['prod_idx_delta']).sum()}; "
                     f"use_async_postsend = {sorted(q['use_async_postsend'].dropna().unique().tolist())}.\n")
    rc = ops[ops["source"] == "reconciliation"]
    if not rc.empty:
        rc = rc.assign(tx_over_lower_bound=rc["measured_port_xmit_packets"] / rc["expected_tx_packets_lower_bound"])
        lines.append("Port counters over the census bracket (per NIC; lower bound = data WQEs × ceil(bytes/4096) + control WQEs; "
                     "ACKs and retransmits make measured larger):\n")
        lines.append(md(rc.groupby(["pair", "transport", "tokens", "host", "nic"])["tx_over_lower_bound"].agg(["median", "min", "max"]).reset_index(),
                        floatfmt="{:.3f}"))

# ---------------- intervals ----------------
if not iv.empty:
    lines.append("## Instrumented intervals (elapsed, one GPU clock; timer resolution 32 ns)\n")
    lines.append("Marker intervals are lane-0 observations at existing sync points of each warp; per-call records are "
                 "sampled calls. Medians below are the median over (repeat, rank) of each run's median; n = total samples.\n")
    for src, modes in (("marks", ["C", "CD8"]), ("records", ["D8", "D32", "DE8", "CD8"])):
        g = iv[(iv["source"] == src) & iv["mode"].isin(modes)]
        if g.empty:
            continue
        s = g.groupby(["pair", "transport", "tokens", "mode", "op", "interval"]).agg(
            n=("n", "sum"), median=("median", "median"), p90=("p90", "median"), p99=("p99", "median"),
            run_median_min=("median", "min"), run_median_max=("median", "max")).reset_index()
        lines.append(f"### {src}\n")
        lines.append(md(s, floatfmt="{:.3f}"))
    defs = iv.drop_duplicates(["op", "interval"])[["op", "interval", "definition"]]
    lines.append("### Interval definitions\n")
    lines.append(md(defs))

open(OUT, "w").write("\n".join(lines))
print(f"wrote {OUT} ({len(lines)} blocks)")
