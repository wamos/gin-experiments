#!/usr/bin/env python3
"""P-RoCE T1 analysis: fit T(f) = C*1000/f + B to per-clock medians.

Method (matches tab:clockfit): for each cell and requested clock, take the
median over repeats of the per-run p50 and of the in-kernel sm_mhz; fit the
six (1/f, p50) points by ordinary least squares; 95% intervals from the
t distribution with n-2 degrees of freedom. C is in effective cycles
(ns * MHz / 1000), B in ns. The clock-sensitive share at F_REF is
(C*1000/F_REF) / (C*1000/F_REF + B). Slowdown = median p50 at the lowest
clock / median p50 at the highest clock.

Usage: analyze_proce_clock.py <stamp_dir> [F_REF=1843]
Writes <stamp_dir>/medians.csv, fits.csv, validity.csv and prints tables.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

d = Path(sys.argv[1])
F_REF = float(sys.argv[2]) if len(sys.argv) > 2 else 1843.0

cells = pd.read_csv(d / "cells.csv")
lib = pd.read_csv(d / "lib.csv")
wire = pd.read_csv(d / "wire.csv")

# Validity: last attempt of each cellno must be valid; wire deltas must be
# nonzero on both NICs and equal in/out across the pair (a write leaves one
# NIC and enters the other; each side's ACKs go the other way).
last = cells.sort_values("attempt").groupby("cellno").tail(1)
w = wire.pivot_table(index=["cellno", "dev"], columns="when",
                     values=["xmit_pkts", "rcv_pkts"], aggfunc="last")
w = pd.DataFrame({"dx": w[("xmit_pkts", "post")] - w[("xmit_pkts", "pre")],
                  "dr": w[("rcv_pkts", "post")] - w[("rcv_pkts", "pre")]}).reset_index()
wv = w.pivot(index="cellno", columns="dev", values=["dx", "dr"])
wv.columns = [f"{a}_{b}" for a, b in wv.columns]
wv = wv.reset_index()
val = last.merge(wv, on="cellno", how="left")
devs = sorted(w["dev"].unique())
a, b = devs[0], devs[1]
val["wire_ok"] = ((val[f"dx_{a}"] > 0) & (val[f"dx_{b}"] > 0)
                  & ((val[f"dx_{a}"] - val[f"dr_{b}"]).abs() <= 0.01 * val[f"dx_{a}"] + 50)
                  & ((val[f"dx_{b}"] - val[f"dr_{a}"]).abs() <= 0.01 * val[f"dx_{b}"] + 50))
val.to_csv(d / "validity.csv", index=False)
bad = val[(val["valid"] != 1) | (~val["wire_ok"])]
print(f"cells: {len(val)}  invalid or wire-suspect: {len(bad)}")
if len(bad):
    print(bad[["cellno", "rep", "req_mhz", "cell", "reason", f"dx_{a}", f"dx_{b}", f"dr_{a}", f"dr_{b}"]].to_string(index=False))
good = set(zip(val.loc[val.valid.eq(1) & val.wire_ok, "rep"],
               val.loc[val.valid.eq(1) & val.wire_ok, "req_mhz"],
               val.loc[val.valid.eq(1) & val.wire_ok, "cell"]))
lib = lib[[(r, q, c) in good for r, q, c in zip(lib.rep, lib.req_mhz, lib.cell)]]

med = (lib.groupby(["cell", "req_mhz"])
          .agg(n=("p50_ns", "size"), p50_ns=("p50_ns", "median"),
               p50_min=("p50_ns", "min"), p50_max=("p50_ns", "max"),
               p99_ns=("p99_ns", "median"), sm_mhz=("sm_mhz", "median"),
               sm_min=("sm_mhz", "min"), sm_max=("sm_mhz", "max"))
          .reset_index().sort_values(["cell", "req_mhz"]))
med.to_csv(d / "medians.csv", index=False)

rows = []
for cell, g in med.groupby("cell"):
    x = 1000.0 / g["sm_mhz"].to_numpy()
    y = g["p50_ns"].to_numpy()
    n = len(x)
    X = np.column_stack([x, np.ones(n)])
    beta, *_ = np.linalg.lstsq(X, y, rcond=None)
    res = y - X @ beta
    dof = n - 2
    s2 = res @ res / dof
    cov = s2 * np.linalg.inv(X.T @ X)
    t = stats.t.ppf(0.975, dof)
    se = np.sqrt(np.diag(cov))
    r2 = 1 - (res @ res) / ((y - y.mean()) @ (y - y.mean()))
    C, B = beta
    sens = C * 1000 / F_REF
    lo, hi = g.iloc[g["sm_mhz"].argmin()], g.iloc[g["sm_mhz"].argmax()]
    rows.append(dict(cell=cell, n_clocks=n, C_cycles=C, C_lo=C - t * se[0], C_hi=C + t * se[0],
                     B_us=B / 1e3, B_lo=(B - t * se[1]) / 1e3, B_hi=(B + t * se[1]) / 1e3,
                     r2=r2, share_at_ref=sens / (sens + B),
                     p50_low_us=lo.p50_ns / 1e3, mhz_low=lo.sm_mhz,
                     p50_high_us=hi.p50_ns / 1e3, mhz_high=hi.sm_mhz,
                     slowdown=lo.p50_ns / hi.p50_ns))
fits = pd.DataFrame(rows)
fits.to_csv(d / "fits.csv", index=False)

pd.set_option("display.width", 200)
print("\nper-clock medians (p50, us):")
tab = med.pivot(index="cell", columns="req_mhz", values="p50_ns") / 1e3
print(tab.round(3).to_string())
print("\nmeasured SM clock (median MHz):")
print(med.pivot(index="cell", columns="req_mhz", values="sm_mhz").round(1).to_string())
print(f"\nfits T = C*1000/f + B  (share at {F_REF:.0f} MHz):")
print(fits.round({"C_cycles": 0, "C_lo": 0, "C_hi": 0, "B_us": 2, "B_lo": 2, "B_hi": 2,
                  "r2": 4, "share_at_ref": 3, "p50_low_us": 3, "p50_high_us": 3,
                  "slowdown": 2}).to_string(index=False))
