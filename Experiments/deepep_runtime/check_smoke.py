#!/usr/bin/env python3
"""check_smoke.py <stamp-or-smoke-dir> -- gate before a matrix: validation flags, census vs expectations,
device QP deltas, per-NIC port packets vs census lower bound, negative intervals. Exit 1 on any failure."""
import sys

import pandas as pd

d = sys.argv[1]
pd.set_option("display.width", 250)
pd.set_option("display.max_columns", 30)
ok = True

# pandas' C parser segfaults on validation.csv in this venv (other CSVs read fine); use the stdlib reader
import csv
v = pd.DataFrame(list(csv.DictReader(open(f"{d}/validation.csv", newline=""))))
for col in ("rank", "record_overflow", "errors"):
    v[col] = pd.to_numeric(v[col])
for col in ("valid", "md5_expected_ok", "full_validation_ok", "kineto_counts_ok"):
    v[col] = v[col].map({"True": True, "False": False})
print(v[["variant", "transport", "rank", "host", "valid", "md5_expected_ok", "full_validation_ok", "record_overflow", "errors",
         "kineto_counts_ok"]].to_string(index=False))
bad = v[~(v["valid"].astype(bool) & v["md5_expected_ok"].astype(bool) & (v["record_overflow"] == 0) & (v["errors"] == 0))]
print("validation failures:", len(bad))
ok &= bad.empty

o = pd.read_csv(f"{d}/operations.csv")
key = ["pair", "transport", "tokens", "rep", "rank", "op", "kind", "dst"]
cen = o[o["source"] == "census_records"].set_index(key)["per_launch_transfers"]
exp = o[o["source"].str.startswith("expected")].set_index(key)["per_launch_transfers"]
j = pd.concat([cen.rename("census"), exp.rename("expected")], axis=1).fillna(0)
mism = j[j["census"] != j["expected"]]
print("census vs expectations: rows", len(j), "mismatches", len(mism))
if len(mism):
    print(mism.head(20).to_string())
ok &= mism.empty

q = o[o["source"] == "device_qp_census"].copy()
if not q.empty:
    c = o[(o["source"] == "census_records") & o["kind"].isin(["rdma_data", "rdma_control"])]
    wq = c.groupby(["pair", "transport", "tokens", "rep", "rank", "dst"]).agg(wqes=("per_launch_wqes", "sum"), launches=("launches", "first")).reset_index()
    m = q.merge(wq, on=["pair", "transport", "tokens", "rep", "rank", "dst"], how="left").fillna({"wqes": 0})
    m["expected_resv"] = m["wqes"] * m["launches_x"]
    qbad = m[(m["resv_head_delta"] != m["expected_resv"]) | (m["resv_head_delta"] != m["prod_idx_delta"])]
    print("device QP: rows", len(m), "resv/prod mismatches", len(qbad), "use_async_postsend", sorted(q["use_async_postsend"].unique()))
    if len(qbad):
        print(qbad[["rank", "dst", "resv_head_delta", "prod_idx_delta", "expected_resv"]].head(20).to_string(index=False))
    ok &= qbad.empty
    idle = o[o["source"] == "device_qp_idle"]
    print("idle bracket QP activity:", int(idle["resv_head_delta"].abs().sum()))
    ok &= int(idle["resv_head_delta"].abs().sum()) == 0

rc = o[o["source"] == "reconciliation"]
if not rc.empty:
    print(rc[["transport", "rank", "host", "nic", "launches", "expected_tx_packets_lower_bound", "measured_port_xmit_packets",
              "measured_port_rcv_packets"]].to_string(index=False))
    lb = rc[rc["measured_port_xmit_packets"] < rc["expected_tx_packets_lower_bound"]]
    print("NICs below tx lower bound:", len(lb))
    ok &= lb.empty

i = pd.read_csv(f"{d}/intervals.csv")
neg = int(i["neg"].fillna(0).sum())
print("negative intervals:", neg)
ok &= neg == 0
print("GATE", "PASS" if ok else "FAIL")
sys.exit(0 if ok else 1)
