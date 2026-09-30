#!/usr/bin/env python3
"""Conditional per-call statistics (rang vs not rang) from cond_records.pkl -> intervals_conditional.csv.
Aggregation follows report_rt.py: per run = (repeat, rank) median over its sampled calls; reported = median over runs
(40 runs per cell = 5 repeats x 8 ranks) with run min/max.

Usage: analyze_conditional.py cond_records.pkl OUT.csv [STAMP_DIR] (default: the archived results/deepep_runtime stamp)."""
import os
import pickle
import sys
from collections import defaultdict

import numpy as np
import pandas as pd

PKL, OUT = sys.argv[1], sys.argv[2]
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
S = sys.argv[3] if len(sys.argv) > 3 else os.path.join(ROOT, "results/deepep_runtime/20260914T092939Z")
res = pickle.load(open(PKL, "rb"))
KIND = {1: "rdma_data", 4: "rdma_control"}
Q = ["inclusive", "wqe", "ready_wait", "post_decision", "exit_sync"]
COMP = Q[1:]
FIELDS = dict(inclusive=(4, 0), wqe=(1, 0), ready_wait=(2, 1), post_decision=(3, 2), exit_sync=(4, 3))
CLASSES = ["all", "rang", "not_rang", "posted_not_rang", "not_posted"]
Q_DEF = {
    (1, "inclusive"): "RDMA data put nvshmemi_ibgda_put_nbi_warp: field4 (after final __syncwarp) - field0 (entry), lane 0",
    (1, "wqe"): "RDMA data put: field1 - field0 = entry to WQE written (key lookup, reserve, WQE stores, first __syncwarp)",
    (1, "ready_wait"): "RDMA data put: field2 - field1 = WQE written to ready-head CAS loop exit",
    (1, "post_decision"): "RDMA data put: field3 - field2 = ready-CAS exit to post decision done (post_send lock, DBR update and doorbell MMIO only if posted/rang; posts only when (slot idx+1)%4==0)",
    (1, "exit_sync"): "RDMA data put: field4 - field3 = post decision to after the final __syncwarp",
    (4, "inclusive"): "RDMA control atomic (nvshmemi_ibgda_amo_nonfetch_add RDMA branch): field4 (after post-code store) - field0 (before ibgda_get_rc); excludes kind 5/6 P2P/local stores that intervals.csv control_inclusive mixes in",
    (4, "wqe"): "RDMA control atomic: field1 - field0 = entry to WQE prepared (get_rc, reserve, WQE stores; no warp sync)",
    (4, "ready_wait"): "RDMA control atomic: field2 - field1 = to ready-head CAS loop exit",
    (4, "post_decision"): "RDMA control atomic: field3 - field2 = post_send (always called: lock, DBR, doorbell MMIO if prod_idx advances) = intervals.csv control_doorbell",
    (4, "exit_sync"): "RDMA control atomic: field4 - field3 = post-code store only (no warp sync)",
}
CLASS_DEF = {"all": "all sampled calls of this kind", "rang": "post code bit 2 set: ibgda_post_send advanced prod_idx and wrote DBR + doorbell",
             "not_rang": "post code bit 2 clear (complement of rang)", "posted_not_rang": "post_send called (bit 1) but prod_idx was already past this WQE (no doorbell write)",
             "not_posted": "post_send not called (not a 4th slot index)"}

# ---- gather per run ----
runs = defaultdict(lambda: defaultdict(list))  # (cell, mode, op, kind) -> run -> list of (f, posted, rang, valid)
census = []
for r in res:
    cell = (r["pair"], r["transport"], r["tokens"])
    run = (r["rep"], r["rank"])
    for (op, k, md), d in r["recs"].items():
        runs[(cell, md, op, k)][run].append(d)
        runs[(cell, "D8+D32", op, k)][run].append(d)
    for (op, k), c in r["census"].items():
        census.append(dict(pair=cell[0], transport=cell[1], tokens=cell[2], rep=run[0], rank=run[1], op=op, kind=k, **{x: c[x] for x in ("launches", "transfers", "posted", "rang", "bytes")},
                           rang_launch_min=int(c["per_launch_rang"].min()) if len(c["per_launch_rang"]) else np.nan,
                           rang_launch_max=int(c["per_launch_rang"].max()) if len(c["per_launch_rang"]) else np.nan,
                           tr_launch_min=int(c["per_launch_transfers"].min()) if len(c["per_launch_transfers"]) else np.nan,
                           tr_launch_max=int(c["per_launch_transfers"].max()) if len(c["per_launch_transfers"]) else np.nan))

out, checks, perrun_rows = [], defaultdict(int), []
for (cell, md, op, k), rd in sorted(runs.items()):
    per = {c: defaultdict(dict) for c in CLASSES}  # class -> quantity -> run -> (median, mean, n)
    pooled = {c: defaultdict(list) for c in CLASSES}
    share = defaultdict(dict)
    for run, lst in rd.items():
        f = np.concatenate([d["f"] for d in lst])
        if not len(f):
            continue
        posted = np.concatenate([d["posted"] for d in lst])
        rang = np.concatenate([d["rang"] for d in lst])
        valid = np.concatenate([d["valid"] for d in lst])
        nz = f != 0
        complete = nz.all(axis=1)
        checks["calls"] += len(f)
        checks["incomplete"] += int((~complete).sum())
        checks["invalid_complete"] += int((complete & ~valid).sum())
        checks["rang_without_posted"] += int((rang & ~posted).sum())
        masks = dict(all=np.ones(len(f), bool), rang=rang, not_rang=~rang, posted_not_rang=posted & ~rang, not_posted=~posted)
        vals = {}
        for q, (e, s) in FIELDS.items():
            ok = nz[:, e] & nz[:, s]
            vals[q] = (np.where(ok, (f[:, e] - f[:, s]).astype(np.float64) / 1e3, np.nan))
            checks["negative"] += int((vals[q][ok] < 0).sum())
            checks["not_32ns_multiple"] += int(((f[ok, e] - f[ok, s]) % 32 != 0).sum())
        csum = np.where(complete, vals["wqe"] + vals["ready_wait"] + vals["post_decision"] + vals["exit_sync"], np.nan)
        checks["sum_ne_inclusive"] += int((np.abs(csum[complete] - vals["inclusive"][complete]) > 1e-9).sum())
        vals["component_sum_per_call"] = csum
        for c in CLASSES:
            m = masks[c]
            share[c][run] = (int(m.sum()), len(f))
            for q, v in vals.items():
                x = v[m & ~np.isnan(v)]
                if len(x):
                    per[c][q][run] = (float(np.median(x)), float(x.mean()), len(x), float(np.percentile(x, 90)))
                    pooled[c][q].append(x)
    base = dict(pair=cell[0], transport=cell[1], tokens=cell[2], rank0_host=cell[0].split("_")[0], mode=md, op=op, kind=KIND[k])
    for c in CLASSES:
        agg_med = {}
        for q in Q + ["component_sum_per_call"]:
            pr = per[c][q]
            if not pr:
                continue
            meds = np.array([v[0] for v in pr.values()])
            means = np.array([v[1] for v in pr.values()])
            px = np.concatenate(pooled[c][q])
            agg_med[q] = float(np.median(meds))
            dfn = Q_DEF.get((k, q), "per-call sum wqe+ready_wait+post_decision+exit_sync over calls with all five stamps (telescopes to inclusive exactly)")
            out.append(dict(**base, rang=c, quantity=q, unit="us", definition=dfn + " | class: " + CLASS_DEF[c], runs=len(pr), n_calls=int(sum(v[2] for v in pr.values())),
                            median_of_run_medians=agg_med[q], run_median_min=float(meds.min()), run_median_max=float(meds.max()),
                            median_of_run_means=float(np.median(means)), pooled_median=float(np.median(px)), pooled_mean=float(px.mean()),
                            pooled_p90=float(np.percentile(px, 90))))
            if md == "D8" and c == "all" and q in ("inclusive", "post_decision"):
                for run, v in pr.items():
                    perrun_rows.append(dict(pair=cell[0], transport=cell[1], tokens=cell[2], rep=run[0], rank=run[1], mode=md, op=op, kind=k, q=q, median=v[0], n=v[2]))
        # non-additivity of medians, per run
        common = set.intersection(*[set(per[c][q]) for q in Q]) if all(per[c][q] for q in Q) else set()
        if common:
            sums = np.array([sum(per[c][q][run][0] for q in COMP) for run in sorted(common)])
            incl = np.array([per[c]["inclusive"][run][0] for run in sorted(common)])
            msum = np.array([sum(per[c][q][run][1] for q in COMP) for run in sorted(common)])
            out.append(dict(**base, rang=c, quantity="sum_of_component_run_medians", unit="us",
                            definition="per run: median(wqe)+median(ready_wait)+median(post_decision)+median(exit_sync); then median/min/max over runs; pooled_median = sum of pooled component medians | class: " + CLASS_DEF[c],
                            runs=len(common), median_of_run_medians=float(np.median(sums)), run_median_min=float(sums.min()), run_median_max=float(sums.max()),
                            median_of_run_means=float(np.median(msum)),
                            pooled_median=float(sum(np.median(np.concatenate(pooled[c][q])) for q in COMP)),
                            pooled_mean=float(sum(np.concatenate(pooled[c][q]).mean() for q in COMP))))
            d = incl - sums
            out.append(dict(**base, rang=c, quantity="inclusive_minus_sum_of_component_medians", unit="us",
                            definition="per run: median(inclusive) - sum of the four component medians (non-additivity of medians); median/min/max over runs | class: " + CLASS_DEF[c],
                            runs=len(common), median_of_run_medians=float(np.median(d)), run_median_min=float(d.min()), run_median_max=float(d.max())))
            out.append(dict(**base, rang=c, quantity="stack_of_reported_component_medians", unit="us",
                            definition="sum over the four components of their reported median_of_run_medians (what a stacked-median bar shows); compare with inclusive median_of_run_medians | class: " + CLASS_DEF[c],
                            runs=len(common), median_of_run_medians=float(sum(agg_med[q] for q in COMP))))
        sh = np.array([a / b for a, b in share[c].values() if b])
        tot = sum(a for a, b in share[c].values()), sum(b for a, b in share[c].values())
        out.append(dict(**base, rang=c, quantity="share_of_sampled_calls", unit="fraction",
                        definition=f"per run: calls in class / all sampled calls of this kind ({md} records); median/min/max over runs; pooled_mean = pooled count ratio | class: " + CLASS_DEF[c],
                        runs=len(sh), n_calls=int(tot[0]), median_of_run_medians=float(np.median(sh)), run_median_min=float(sh.min()), run_median_max=float(sh.max()),
                        pooled_mean=tot[0] / tot[1] if tot[1] else np.nan))

# ---- census counts (mode F, every call, 20 launches per instrumented run) ----
cdf = pd.DataFrame(census)
for (pair, tr, tok, op, k), g in cdf.groupby(["pair", "transport", "tokens", "op", "kind"]):
    base = dict(pair=pair, transport=tr, tokens=tok, rank0_host=pair.split("_")[0], mode="F_census", op=op, kind=KIND[k])
    for c, col in (("all", "transfers"), ("rang", "rang"), ("posted", "posted")):
        v = g[col] / g["launches"]
        row = dict(**base, rang=c if c != "posted" else "posted_any", quantity="calls_per_rank_per_launch", unit="calls",
                   definition=f"census (mode F, all calls recorded): {col} per rank per launch = count / 20 launches for one (repeat, rank); median/min/max over runs; pooled_mean = mean over runs; launch_min/max over single launches",
                   runs=len(g), n_calls=int(g[col].sum()), median_of_run_medians=float(v.median()), run_median_min=float(v.min()), run_median_max=float(v.max()), pooled_mean=float(v.mean()))
        if c == "all":
            row.update(launch_min=float(g["tr_launch_min"].min()), launch_max=float(g["tr_launch_max"].max()))
        if c == "rang":
            row.update(launch_min=float(g["rang_launch_min"].min()), launch_max=float(g["rang_launch_max"].max()))
        out.append(row)
    sh = g["rang"] / g["transfers"]
    out.append(dict(**base, rang="rang", quantity="share_of_calls", unit="fraction",
                    definition="census: doorbell-ringing calls / all calls of this kind, per run; median/min/max over runs; pooled_mean = pooled ratio",
                    runs=len(g), n_calls=int(g["rang"].sum()), median_of_run_medians=float(sh.median()), run_median_min=float(sh.min()), run_median_max=float(sh.max()),
                    pooled_mean=float(g["rang"].sum() / g["transfers"].sum())))
    bpt = g["bytes"] / g["transfers"]
    out.append(dict(**base, rang="all", quantity="bytes_per_call", unit="B", definition="census: recorded bytes (meta field 6 low 32 bits) / calls, per run",
                    runs=len(g), median_of_run_medians=float(bpt.median()), run_median_min=float(bpt.min()), run_median_max=float(bpt.max())))

res_df = pd.DataFrame(out)
res_df.to_csv(OUT, index=False, float_format="%.6g")
print(dict(checks))

# ---- validation against intervals.csv (per-run medians, class all, D8) and operations.csv ----
iv = pd.read_csv(S + "/intervals.csv", low_memory=False)
pr = pd.DataFrame(perrun_rows)
mp = {(1, "inclusive"): "post_inclusive", (1, "post_decision"): "post_doorbell", (4, "post_decision"): "control_doorbell"}
pr["interval"] = [mp.get((k, q)) for k, q in zip(pr["kind"], pr["q"])]
pr = pr.dropna(subset=["interval"])
j = pr.merge(iv[iv.source == "records"][["pair", "transport", "tokens", "rep", "rank", "mode", "op", "interval", "median", "n"]],
             on=["pair", "transport", "tokens", "rep", "rank", "mode", "op", "interval"], suffixes=("", "_iv"))
print("validation vs intervals.csv: rows", len(j), "median mismatches", int((np.abs(j["median"] - j["median_iv"]) > 1e-9).sum()),
      "n mismatches", int((j["n"] != j["n_iv"]).sum()))
ops = pd.read_csv(S + "/operations.csv", low_memory=False)
cen = ops[ops.source == "census_records"].groupby(["pair", "transport", "tokens", "rep", "rank", "op", "kind"])[["per_launch_transfers", "per_launch_doorbells", "per_launch_posted"]].sum().reset_index()
cdf["kind"] = cdf["kind"].map(KIND)
jj = cdf.merge(cen, on=["pair", "transport", "tokens", "rep", "rank", "op", "kind"])
print("census vs operations.csv: rows", len(jj), "transfer mismatches", int((np.abs(jj.transfers / jj.launches - jj.per_launch_transfers) > 1e-9).sum()),
      "doorbell mismatches", int((np.abs(jj.rang / jj.launches - jj.per_launch_doorbells) > 1e-9).sum()),
      "posted mismatches", int((np.abs(jj.posted / jj.launches - jj.per_launch_posted) > 1e-9).sum()))
print(len(res_df), "rows ->", OUT)
