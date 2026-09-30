#!/usr/bin/env python3
"""analyze_rt.py --stamp results/deepep_runtime/<stamp> [--expect-md5 A=<md5> --expect-md5 I=<md5>]

Reads raw/runs/<pair>/<variant>_<transport>_t<tokens>/r<rep>/rank*.{json,npz} written by ll_runtime.py and writes
into the stamp directory:
  validation.csv              one row per run x rank: extension identity, correctness, record-capacity checks
  kernel_times.csv            one row per run x rank x mode (+ rank 'max' straggler rows): CUDA-event and kineto stats
  summary.csv                 paired-repeat summary per pair x cell x mode x rank: median of per-repeat medians, range
  instrumentation_overhead.csv  A->B across processes (same repeat) and B->{C,D..} within a process

Units: microseconds. Event = CUDA-event interval on the caller's stream (see ll_runtime.py timing contract);
kernel = kineto GPU-kernel duration from separate profiled launches. No cross-GPU timestamp arithmetic is done;
the 'max' rank is the per-iteration maximum of per-rank durations (a straggler metric, not a span).
"""
import argparse
import glob
import json
import os
import re

import numpy as np
import pandas as pd

ap = argparse.ArgumentParser()
ap.add_argument("--stamp", required=True)
ap.add_argument("--expect-md5", action="append", default=[])
args = ap.parse_args()
expect = dict(e.split("=", 1) for e in args.expect_md5)
RUNS = os.path.join(args.stamp, "raw", "runs")


def q(a, p):
    return float(np.percentile(a, p)) if len(a) else np.nan


def load_runs():
    runs = []
    for rdir in sorted(glob.glob(os.path.join(RUNS, "*", "*_*_t*", "r*"))):
        pair = rdir.split(os.sep)[-3]
        cell = rdir.split(os.sep)[-2]
        m = re.fullmatch(r"(\w)_(nvl|rdma)_t(\d+)", cell)
        rep = int(os.path.basename(rdir)[1:])
        ranks = {}
        for j in sorted(glob.glob(os.path.join(rdir, "rank*.json"))):
            r = int(re.search(r"rank(\d+)\.json", j).group(1))
            meta = json.load(open(j))
            npz = j[:-5] + ".npz"
            arr = dict(np.load(npz, allow_pickle=False)) if os.path.exists(npz) else {}
            ranks[r] = (meta, arr)
        runs.append(dict(dir=rdir, pair=pair, cell=cell, variant=m.group(1), transport=m.group(2), tokens=int(m.group(3)),
                         rep=rep, ranks=ranks))
    return runs


runs = load_runs()
val_rows, kt_rows = [], []
for run in runs:
    key = dict(pair=run["pair"], variant=run["variant"], transport=run["transport"], tokens=run["tokens"], rep=run["rep"])
    per_iter_total = {}
    for r, (meta, arr) in sorted(run["ranks"].items()):
        fv = meta.get("full_validation", {})
        fails = meta.get("iteration_check_failures", {})
        ovf = 0
        for op in ("dispatch", "combine"):
            idx, val = arr.get(f"{op}_mark_idx"), arr.get(f"{op}_mark_val")
            if idx is not None and len(idx):
                ovf += int(val[idx[:, 3] == 14].sum())
        md5_ok = (expect.get(run["variant"]) in (None, meta.get("C_md5")))
        val_rows.append(dict(**key, rank=r, host=meta.get("host"), cuda_device=meta.get("cuda_device"), C_md5=meta.get("C_md5"),
                             md5_expected_ok=md5_ok, has_rt=meta.get("has_rt"), valid=meta.get("valid"),
                             full_validation_ok=all(v.get("ok") for v in fv.values()) if fv else False,
                             full_validation_n=len(fv), reference_count_ok=meta.get("reference", {}).get("count_ok"),
                             reference_combine_body_diff=meta.get("reference", {}).get("combine_body_diff"),
                             **{f"iter_fail_{k}": v for k, v in fails.items()},
                             n_checked_iterations=len(arr.get("checks", [])),
                             routes_source=meta.get("routes", {}).get("source"), topk_sha=meta.get("routes", {}).get("topk_idx"),
                             x_perf_sha=meta.get("routes", {}).get("x_perf"), valid_routes=meta.get("routes", {}).get("valid_routes"),
                             kineto_counts_ok=(meta.get("kineto", {}).get("n_dispatch_kernels") == meta.get("kineto", {}).get("n_iter")
                                               == meta.get("kineto", {}).get("n_combine_kernels")) if "kineto" in meta else None,
                             kineto_dispatch_name=(meta.get("kineto", {}).get("dispatch_name") or "")[:90],
                             record_overflow=ovf, errors=len(meta.get("errors", [])),
                             geom_dispatch=";".join(map(str, (meta.get("geom_final") or meta.get("geom_after_timed") or [[None]])[0][:5])),
                             geom_combine=";".join(map(str, (meta.get("geom_final") or meta.get("geom_after_timed") or [[None], [None]])[-1][:5])),
                             num_rdma_bytes=meta.get("num_rdma_bytes"), cpu_affinity_n=len(meta.get("cpu_affinity", [])),
                             nvshmem_disable_p2p=meta.get("env", {}).get("NVSHMEM_DISABLE_P2P")))
        if "timed_event_ms" not in arr:
            continue
        ev = arr["timed_event_ms"] * 1e3
        modes = arr["timed_mode"]
        its = arr["timed_iter"]
        kin_ok = "kineto_kernel_us" in arr
        for mode in sorted(set(modes.tolist())):
            sel = modes == mode
            row = dict(**key, rank=r, host=meta.get("host"), mode=mode, n_timed=int(sel.sum()))
            for j, name in enumerate(("dispatch", "combine", "total")):
                a = ev[sel, j]
                row.update({f"event_{name}_median": q(a, 50), f"event_{name}_mean": float(a.mean()), f"event_{name}_p95": q(a, 95),
                            f"event_{name}_min": float(a.min()), f"event_{name}_max": float(a.max())})
            if kin_ok:
                ks = arr["kineto_mode"] == mode
                for j, name in enumerate(("dispatch", "combine")):
                    a = arr["kineto_kernel_us"][ks, j]
                    row.update({f"kernel_{name}_n": int(ks.sum()), f"kernel_{name}_median": q(a, 50), f"kernel_{name}_mean": float(a.mean()) if len(a) else np.nan,
                                f"kernel_{name}_p95": q(a, 95)})
                    b = arr["kineto_event_ms"][ks, j] * 1e3
                    row[f"profiled_event_{name}_median"] = q(b, 50)
            kt_rows.append(row)
            for it, t in zip(its[sel], ev[sel, 2]):
                per_iter_total.setdefault((mode, int(it)), []).append(t)
    n_ranks = len(run["ranks"])
    for mode in sorted({m for m, _ in per_iter_total}):
        mx = np.array([max(v) for (m, _), v in per_iter_total.items() if m == mode and len(v) == n_ranks])
        if len(mx):
            kt_rows.append(dict(**key, rank="max", host="", mode=mode, n_timed=len(mx), event_total_median=q(mx, 50),
                                event_total_mean=float(mx.mean()), event_total_p95=q(mx, 95), event_total_min=float(mx.min()),
                                event_total_max=float(mx.max())))

val = pd.DataFrame(val_rows)
kt = pd.DataFrame(kt_rows)
val.to_csv(os.path.join(args.stamp, "validation.csv"), index=False)
kt.to_csv(os.path.join(args.stamp, "kernel_times.csv"), index=False)

# ---------------- paired repeat summary ----------------
metrics = [c for c in kt.columns if c.startswith(("event_", "kernel_", "profiled_event_")) and c.endswith(("_median", "_p95"))]
kt["rank_s"] = kt["rank"].astype(str)
srows = []
for (pair, variant, transport, tokens, mode, rank_s), g in kt.groupby(["pair", "variant", "transport", "tokens", "mode", "rank_s"]):
    row = dict(pair=pair, variant=variant, transport=transport, tokens=tokens, mode=mode, rank=rank_s,
               host=g["host"].iloc[0], repeats=g["rep"].nunique())
    for mcol in metrics:
        v = g.groupby("rep")[mcol].median().dropna()
        if len(v):
            row[f"{mcol}_rep_median"] = float(v.median())
            row[f"{mcol}_rep_min"] = float(v.min())
            row[f"{mcol}_rep_max"] = float(v.max())
    srows.append(row)
summary = pd.DataFrame(srows)
summary.to_csv(os.path.join(args.stamp, "summary.csv"), index=False)

# ---------------- instrumentation overhead ----------------
orows = []
num = kt[kt["rank_s"] != "max"]


def ratios(base, other, metric):
    """per repeat: median over ranks of other/base (same rank); returns per-repeat series"""
    m = base.merge(other, on=["pair", "transport", "tokens", "rep", "rank_s"], suffixes=("_b", "_o"))
    if m.empty:
        return pd.Series(dtype=float), pd.Series(dtype=float)
    m["ratio"] = m[f"{metric}_o"] / m[f"{metric}_b"]
    return m.groupby("rep")["ratio"].median(), m.groupby("rep")["ratio"].agg(lambda s: s.max())


for (pair, transport, tokens), g in num.groupby(["pair", "transport", "tokens"]):
    base_A = g[g["mode"] == "A"]
    base_B = g[g["mode"] == "B"]
    comps = [("A", "B", base_A, base_B)] + [("B", m, base_B, g[g["mode"] == m]) for m in sorted(set(g["mode"])) if m not in ("A", "B")]
    for bname, oname, b, o in comps:
        if b.empty or o.empty:
            continue
        for metric in ("event_total_median", "event_total_p95", "event_dispatch_median", "event_dispatch_p95",
                       "event_combine_median", "event_combine_p95", "kernel_dispatch_median", "kernel_dispatch_p95",
                       "kernel_combine_median", "kernel_combine_p95"):
            if metric not in b or metric not in o:
                continue
            per_rep, worst_rank = ratios(b, o, metric)
            per_rep = per_rep.dropna()
            if per_rep.empty:
                continue
            budget = 0.02 if metric.endswith("_median") else 0.05
            orows.append(dict(pair=pair, transport=transport, tokens=tokens, base=bname, variant_mode=oname, metric=metric,
                              repeats=len(per_rep), ratio_rep_median=float(per_rep.median()), ratio_rep_min=float(per_rep.min()),
                              ratio_rep_max=float(per_rep.max()), worst_rank_ratio_max=float(worst_rank.max()),
                              per_repeat=";".join(f"{x:.4f}" for x in per_rep), budget=budget,
                              within_budget=bool(abs(per_rep.median() - 1) <= budget)))
ov = pd.DataFrame(orows)
ov.to_csv(os.path.join(args.stamp, "instrumentation_overhead.csv"), index=False)

pd.set_option("display.width", 250)
pd.set_option("display.max_columns", 40)
print(val[["pair", "variant", "transport", "tokens", "rep", "rank", "host", "valid", "md5_expected_ok", "full_validation_ok",
           "record_overflow", "errors"]].to_string(index=False))
if not summary.empty:
    cols = [c for c in ("pair", "variant", "transport", "tokens", "mode", "rank", "host", "repeats", "event_total_median_rep_median",
                        "event_dispatch_median_rep_median", "event_combine_median_rep_median", "kernel_dispatch_median_rep_median",
                        "kernel_combine_median_rep_median") if c in summary]
    print(summary[cols].to_string(index=False))
if not ov.empty:
    print(ov[["pair", "transport", "tokens", "base", "variant_mode", "metric", "repeats", "ratio_rep_median", "ratio_rep_min",
              "ratio_rep_max", "within_budget"]].to_string(index=False))
