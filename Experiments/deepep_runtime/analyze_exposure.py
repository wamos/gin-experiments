#!/usr/bin/env python3
"""analyze_exposure.py --stamp results/deepep_runtime/<stamp> [--modes CD8,F]

Per-warp elapsed-time exposure from executions that carry BOTH progress marks and per-call records of the same
warp (modes CD<P> for sampled warps, F for all warps). For every recorded (launch, SM, warp):

  post_sum     = sum over that warp's recorded RDMA data puts of (exit - entry)          [kind 1]
  ctl_sum      = its recorded control notification (atomic or P2P/local store), entry to exit   [kinds 4-6]
  copy_sum     = dispatch peer/local warp copies (kinds 2/3) or combine token copies (fields 9..8)
  wait_sum     = the warp's role waits from marks: dispatch count_wait + recv_wait; combine flag_wait + recv_wait
  lifetime     = warp END - ENTRY marks (lane-0 observations on one GPU clock)
  exposure_*   = sum / lifetime  (elapsed-time exposure of that warp; includes stalls; NOT a share of kernel time,
                 NOT SM utilization; warps overlap, so these never add up to the kernel duration)

A warp is kept only if none of its token slots overflowed and, for CD<P>, it was selected by the flag rule (all of
its calls recorded). Output: exposure.csv (per run x rank x mode x op x role distributions).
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
ap.add_argument("--modes", default="CD8,F")
args = ap.parse_args()
want = set(args.modes.split(","))
SM, W, NM, NS, NF = 132, 32, 20, 5, 10
D = dict(ENTRY=0, CNT_WAIT_START=3, CNT_WAIT_END=4, RECV_WAIT_START=8, RECV_WAIT_END=9, END=11)
C = dict(ENTRY=0, FLAG_WAIT_START=4, FLAG_WAIT_END=5, RECV_WAIT_START=8, RECV_WAIT_END=9, END=18)
OVF = 14


def q(a, p):
    return float(np.percentile(a, p)) if len(a) else np.nan


rows = []
for rdir in sorted(glob.glob(os.path.join(args.stamp, "raw", "runs", "*", "I_*_t*", "r*"))):
    pair = rdir.split(os.sep)[-3]
    m = re.fullmatch(r"I_(nvl|rdma)_t(\d+)", rdir.split(os.sep)[-2])
    transport, tokens, rep = m.group(1), int(m.group(2)), int(os.path.basename(rdir)[1:])
    for j in sorted(glob.glob(os.path.join(rdir, "rank*.json"))):
        meta = json.load(open(j))
        arr = dict(np.load(j[:-5] + ".npz"))
        r = meta["rank"]
        mode_of = dict(zip(arr["timed_iter"].tolist(), arr["timed_mode"].tolist()))
        mode_of.update(dict(zip(arr.get("kineto_iter", np.zeros(0)).tolist(), arr.get("kineto_mode", np.zeros(0)).tolist())))
        mark_iter, put_iter = arr["mark_iter"], arr["put_iter"]
        it2mark = {int(it): k for k, it in enumerate(mark_iter)}
        for op, MK in (("dispatch", D), ("combine", C)):
            mi, mv = arr[f"{op}_mark_idx"], arr[f"{op}_mark_val"]
            pi, pr = arr[f"{op}_put_idx"], arr[f"{op}_put_rows"]
            marks = {}
            for (L, s, w, slot), val in zip(mi.tolist(), mv.tolist()):
                marks.setdefault((L, s, w), {})[slot] = val
            # group records by (put launch, sm, warp)
            recs = {}
            for (L, s, w, slot), row in zip(pi.tolist(), pr):
                recs.setdefault((L, s, w), []).append((slot, row))
            for (PL, s, w), lst in recs.items():
                it = int(put_iter[PL])
                mode = mode_of.get(it)
                if mode not in want or it not in it2mark:
                    continue
                mk = marks.get((it2mark[it], s, w))
                if not mk or MK["ENTRY"] not in mk or MK["END"] not in mk or mk.get(OVF, 0):
                    continue
                life = (mk[MK["END"]] - mk[MK["ENTRY"]]) / 1e3
                if life <= 0:
                    continue
                post = ctl = copy = 0.0
                n_post = 0
                for slot, row in lst:
                    kind = int(row[5]) & 0xFF
                    if kind == 1 and row[4] and row[0]:
                        post += (row[4] - row[0]) / 1e3
                        n_post += 1
                    elif kind in (4, 5, 6) and row[4] and row[0]:
                        ctl += (row[4] - row[0]) / 1e3
                    if op == "dispatch" and kind in (2, 3) and row[8] and row[0]:
                        copy += (row[8] - row[0]) / 1e3
                    if op == "combine" and row[8] and row[9]:
                        copy += (row[8] - row[9]) / 1e3
                if op == "dispatch":
                    wait = sum((mk[b] - mk[a]) / 1e3 for a, b in ((MK["CNT_WAIT_START"], MK["CNT_WAIT_END"]),
                                                                   (MK["RECV_WAIT_START"], MK["RECV_WAIT_END"])) if a in mk and b in mk)
                else:
                    wait = sum((mk[b] - mk[a]) / 1e3 for a, b in ((MK["FLAG_WAIT_START"], MK["FLAG_WAIT_END"]),
                                                                   (MK["RECV_WAIT_START"], MK["RECV_WAIT_END"])) if a in mk and b in mk)
                role = "posting" if n_post else ("control" if ctl else "other")
                rows.append(dict(pair=pair, transport=transport, tokens=tokens, rep=rep, rank=r, host=meta["host"], mode=mode, op=op,
                                 role=role, n_post=n_post, lifetime_us=life, post_sum_us=post, ctl_sum_us=ctl, copy_sum_us=copy,
                                 wait_sum_us=wait))

df = pd.DataFrame(rows)
os.makedirs(os.path.join(args.stamp, "raw", "derived"), exist_ok=True)
df.to_csv(os.path.join(args.stamp, "raw", "derived", "exposure_per_warp.csv.gz"), index=False)
out = []
if not df.empty:
    for c in ("post", "ctl", "copy", "wait"):
        df[f"exposure_{c}"] = df[f"{c}_sum_us"] / df["lifetime_us"]
    for key, g in df.groupby(["pair", "transport", "tokens", "mode", "op", "role"]):
        rec = dict(zip(["pair", "transport", "tokens", "mode", "op", "role"], key), warps=len(g), runs=g[["rep", "rank"]].drop_duplicates().shape[0])
        for c in ("lifetime_us", "post_sum_us", "ctl_sum_us", "copy_sum_us", "wait_sum_us", "exposure_post", "exposure_ctl",
                  "exposure_copy", "exposure_wait"):
            per_run = g.groupby(["rep", "rank"])[c].median()
            rec[f"{c}_median"] = float(per_run.median())
            rec[f"{c}_run_min"] = float(per_run.min())
            rec[f"{c}_run_max"] = float(per_run.max())
            rec[f"{c}_p90_pooled"] = q(g[c].values, 90)
        out.append(rec)
res = pd.DataFrame(out)
res.to_csv(os.path.join(args.stamp, "exposure.csv"), index=False)
pd.set_option("display.width", 250)
pd.set_option("display.max_columns", 40)
if not res.empty:
    print(res[["transport", "tokens", "mode", "op", "role", "warps", "runs", "lifetime_us_median", "post_sum_us_median", "exposure_post_median",
               "exposure_ctl_median", "exposure_copy_median", "exposure_wait_median"]].to_string(index=False))
print(f"{len(df)} warps -> exposure.csv")
